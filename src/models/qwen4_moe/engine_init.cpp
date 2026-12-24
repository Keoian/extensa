#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::models::qwen4_moe {

namespace {
// EXTENSA_VRAM_KV_PAGES: hot VRAM KV page cap override; -1 when unset or negative (an empty value counts as 0).
int64_t vram_kv_pages_override_env() {
    const char* env = std::getenv("EXTENSA_VRAM_KV_PAGES");
    if (env == nullptr) return -1;
    const int v = std::atoi(env);
    return (v >= 0) ? static_cast<int64_t>(v) : -1;
}
}  // namespace

void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]) {
    constexpr int32_t kEos = Qwen4A3BShape::kEotTokenId;  // 248044 (<|endoftext|>)
    int64_t ctx[3];
    ctx[0] = tok;
    bool cut = (prev1 < 0 || prev1 == kEos);
    ctx[1] = cut ? kEos : prev1;
    cut = cut || (prev2 < 0 || prev2 == kEos);
    ctx[2] = cut ? kEos : prev2;

    const uint64_t m0 = static_cast<uint64_t>(ple.layer_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(ple.layer_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(ple.layer_multipliers[2]);

    const uint64_t mix2 = (static_cast<uint64_t>(ctx[0]) * m0) ^ (static_cast<uint64_t>(ctx[1]) * m1);
    const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(ctx[2]) * m2);

    for (uint32_t g = 0; g < 8; ++g) {
        const uint64_t v2 = static_cast<uint64_t>(ple.head_vocab_sizes[g]);
        const uint64_t o2 = static_cast<uint64_t>(ple.head_offsets[g]);
        out_rows[g] = (mix2 % v2) + o2;

        const uint64_t v3 = static_cast<uint64_t>(ple.head_vocab_sizes[8 + g]);
        const uint64_t o3 = static_cast<uint64_t>(ple.head_offsets[8 + g]);
        out_rows[8 + g] = (mix3 % v3) + o3;
    }
}

PleCacheLayout compute_ple_cache_layout(uint32_t requested_mb) {
    const uint32_t clamped = std::clamp(requested_mb, PleCacheLayout::kMinMb, PleCacheLayout::kMaxMb);
    uint32_t pow2_mb = 1u;
    while ((pow2_mb << 1) <= clamped) pow2_mb <<= 1;

    constexpr uint32_t kRowsPerMib = (1024u * 1024u) / Qwen4A3BShape::kPleRowDim;
    const uint32_t entries = pow2_mb * kRowsPerMib;
    uint32_t log2_entries = 0u;
    for (uint32_t v = entries; v > 1u; v >>= 1) ++log2_entries;

    PleCacheLayout layout;
    layout.cache_mb = pow2_mb;
    layout.entries = entries;
    layout.mask = entries - 1u;
    layout.hash_shift = 64u - log2_entries;
    return layout;
}

uint32_t compute_dynamic_verify_window(const float* draft_probs,
                                       uint32_t max_V,
                                       float conf_thresh,
                                       uint32_t min_V) {
    if (max_V <= 1u) return max_V;
    const uint32_t eff_min = std::min<uint32_t>(std::max<uint32_t>(min_V, 1u), max_V);
    if (draft_probs == nullptr || conf_thresh <= 0.0f || max_V <= eff_min) {
        return max_V;
    }
    float cum = 1.0f;
    uint32_t adapt_V = 1u;
    for (uint32_t p = 0u; p + 1u < max_V; ++p) {
        const float pr = std::clamp(draft_probs[p], 0.0f, 1.0f);
        cum *= pr;
        const uint32_t next_V = p + 2u;
        if (next_V <= eff_min) {
            adapt_V = next_V;
            continue;
        }
        if (cum < conf_thresh) break;
        adapt_V = next_V;
    }
    return adapt_V;
}

uint32_t compute_stochastic_verify_window(const float* draft_probs, uint32_t max_V) {
    if (draft_probs == nullptr || max_V <= 3u) return max_V;
    float cum = 1.0f;
    uint32_t adapt_V = 1u;
    const uint32_t min_V = (draft_probs[0] >= 0.35f) ? 4u : 3u;
    for (uint32_t p = 0u; p + 1u < max_V; ++p) {
        const float pr = draft_probs[p];
        cum *= pr;
        ++adapt_V;
        if (adapt_V >= min_V && (cum < 0.015f || pr < 0.14f)) break;
    }
    return adapt_V;
}

uint32_t compute_promo_burst_limit(float round_miss_rate,
                                   float miss_ema,
                                   uint32_t rounds_since_prefill,
                                   uint32_t base_burst,
                                   uint32_t max_burst) {
    if (max_burst == 0u) return 0u;
    const uint32_t base = std::min<uint32_t>(std::max<uint32_t>(base_burst, 1u), max_burst);
    const float rm = std::clamp(round_miss_rate, 0.0f, 1.0f);
    const float em = std::clamp(miss_ema, 0.0f, 1.0f);
    const float eff_miss = std::max(rm, em);
    const bool sudden_spike = (rm >= em + 0.08f && rm >= 0.35f);
    const bool post_prefill = (rounds_since_prefill <= 6u);

    // Steady-state burst fits inside the ~2.9 ms lm_head + DFlash2 draft overlap window (0 PCIe spillover);
    // burst 3x-4x ONLY during transient cold-start warm-up, sudden topic spikes, or severe (>42%) miss rates.
    uint32_t target = base;
    if (em >= 0.42f || (post_prefill && eff_miss >= 0.35f) || (sudden_spike && rm >= 0.45f)) {
        target = base * 4u;  // 4x burst on severe cold spike (e.g. 72/round)
    } else if ((post_prefill && eff_miss >= 0.22f) || sudden_spike) {
        target = base * 3u;  // 3x burst on post-prefill cold warm-up or sudden topic switch (e.g. 54/round)
    } else if (eff_miss >= 0.30f) {
        target = (base * 4u) / 3u;  // mild 1.33x bump (e.g. 24/round, stays within overlap window)
    }
    return std::min<uint32_t>(target, max_burst);
}

uint32_t default_ple_cache_mb_for_host_ram(uint64_t total_host_ram_bytes) {
    return (total_host_ram_bytes >= PleCacheLayout::kHighRamThresholdBytes)
               ? PleCacheLayout::kHighRamDefaultMb
               : PleCacheLayout::kDefaultMb;
}


Qwen4Engine::~Qwen4Engine() {
    ple_prefetch_join();
    shadow_presync_join();
    if (cpu_check_mode_ != 0u) cpu_check_report("exit");
    release();
}

void Qwen4Engine::release() {
    shadow_presync_join();
    {
        std::string ignore_err;
        (void) ple_anchor_prefetch_wait(ignore_err);  // the worker writes the PLE row cache
    }
    if (commit_stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(commit_stream_, ignore_err);
    }
    if (stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(stream_, ignore_err);
    }
    commit_pending_ = false;
    decode_graphs_.release();
    layer_graph_release();
    vision_.release();
    cpu_pool_.shutdown();
    blas_.release();
    deferred_active_slots_ = 0xFFFFFFFFu;
    if (ev_a_) { cuda_event_destroy(ev_a_); ev_a_ = nullptr; }
    if (ev_b_) { cuda_event_destroy(ev_b_); ev_b_ = nullptr; }
    if (ev_gpu_done_) { cuda_event_destroy(ev_gpu_done_); ev_gpu_done_ = nullptr; }
    if (ev_pre_h2d_) { cuda_event_destroy(ev_pre_h2d_); ev_pre_h2d_ = nullptr; }
    if (ev_combine_done_) { cuda_event_destroy(ev_combine_done_); ev_combine_done_ = nullptr; }
    if (ev_promo_wait_) { cuda_event_destroy(ev_promo_wait_); ev_promo_wait_ = nullptr; }
    if (ev_promo_batch_done_) { cuda_event_destroy(ev_promo_batch_done_); ev_promo_batch_done_ = nullptr; }
    if (ev_promo_gate_) { cuda_event_destroy(ev_promo_gate_); ev_promo_gate_ = nullptr; }
    if (ev_promo_tail_done_) { cuda_event_destroy(ev_promo_tail_done_); ev_promo_tail_done_ = nullptr; }
    pending_tail_promos_.clear();
    if (ev_promo_t0_) { cuda_event_destroy(ev_promo_t0_); ev_promo_t0_ = nullptr; }
    if (ev_promo_t1_) { cuda_event_destroy(ev_promo_t1_); ev_promo_t1_ = nullptr; }
    promo_deferred_.clear();
    promo_deferred_pos_ = 0u;
    promo_batch_event_pending_ = false;
    promo_t_pending_ = false;
    if (ev_pcie_dma_done_) { cuda_event_destroy(ev_pcie_dma_done_); ev_pcie_dma_done_ = nullptr; }
    if (ev_commit_fork_) { cuda_event_destroy(ev_commit_fork_); ev_commit_fork_ = nullptr; }
    if (ev_commit_done_) { cuda_event_destroy(ev_commit_done_); ev_commit_done_ = nullptr; }
    if (ev_arm_start_) { cuda_event_destroy(ev_arm_start_); ev_arm_start_ = nullptr; }
    if (ev_arm_end_) { cuda_event_destroy(ev_arm_end_); ev_arm_end_ = nullptr; }
    arm_probe_pending_ = false;
    arm_probe_hits_ = 0u;
    if (ev_router_) { cuda_event_destroy(ev_router_); ev_router_ = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (commit_stream_) { cuda_stream_destroy(commit_stream_); commit_stream_ = nullptr; }
    if (copy_stream_) { cuda_stream_destroy(copy_stream_); copy_stream_ = nullptr; }
    if (q8_stream_) { cuda_stream_destroy(q8_stream_); q8_stream_ = nullptr; }
    if (promo_stream_) { cuda_stream_destroy(promo_stream_); promo_stream_ = nullptr; }
    if (ev_q8_done_) { cuda_event_destroy(ev_q8_done_); ev_q8_done_ = nullptr; }
    if (stream_) {
        std::string ignore_err;
        (void) reset_stream_l2_persist_window(stream_, ignore_err);
        cuda_stream_destroy(stream_);
        stream_ = nullptr;
    }
    if (h_pinned_block_) {
        cuda_free_pinned_small(h_pinned_block_);
        h_pinned_block_ = nullptr;
        d_pinned_map_ = nullptr;
    }
    if (h_skip_logits_) {
        cuda_free_pinned_small(h_skip_logits_);
        h_skip_logits_ = nullptr;
        d_skip_logits_ = nullptr;
    }
    if (h_mega_pinned_) {
        cuda_free_pinned_small(h_mega_pinned_);
        h_mega_pinned_ = nullptr;
        h_mega_pinned_bytes_ = 0;
    }
    if (h_prefill_cpu_mixed_) {
        cuda_free_pinned_small(h_prefill_cpu_mixed_);
        h_prefill_cpu_mixed_ = nullptr;
    }
    if (h_prefill_cpu_out_) {
        cuda_free_pinned_small(h_prefill_cpu_out_);
        h_prefill_cpu_out_ = nullptr;
    }
    h_prefill_cpu_cap_toks_ = 0;
    for (auto& pm : kv_pages_) {
        if (pm.host_ptr) {
            cuda_free_pinned_small(pm.host_ptr);
            pm.host_ptr = nullptr;
        }
        if (pm.idx_host_ptr) {
            cuda_free_pinned_small(pm.idx_host_ptr);
            pm.idx_host_ptr = nullptr;
        }
    }
    kv_pages_.clear();
    trim_host_kv_pool(0u);
    release_nvme_stage_chunks();
    close_nvme_spill_file();
    nvme_page_layer_to_slot_.clear();
    h_nvme_cells_buf_.clear();
    h_nvme_spill_bounce_.clear();
    nvme_page_mask_.fill(0ull);
    nvme_spilled_pages_ = 0;
    nvme_next_slot_ = 0;
    host_kv_pages_ = 0;
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = 0;
    idx_scores_dyn_vram_.release();
    d_idx_scores_ = nullptr;
    d_idx_scores_static_ = nullptr;
    d_idx_scores_static_cap_blocks_ = 0;
    d_idx_scores_cap_blocks_ = 0;
    d_idx_scores_borrowed_slots_ = 0;
    radix_cache_.clear();
    disk_cache_.close();
    in_place_round_promos_.clear();
    d_decode_pcie_stage_ = nullptr;
    d_p_unique_slots_ = nullptr;
    ops::q6_lmhead_cluster_free(lmhead_cluster_idx_);
    lmhead_cluster_scratch_vram_.release();
    if (drafter_) drafter_->set_lmhead_cluster_index(nullptr, nullptr);
    runtime_vram_.release();
    vk_igpu_.release();
    w_ = nullptr;
    drafter_ = nullptr;
}

bool Qwen4Engine::init(Qwen4Weights* weights,
                       uint32_t max_ctx,
                       std::string& err,
                       DFlash2Drafter* drafter,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool q4_kv,
                       AutoFitRequest auto_fit) {
    using S = Qwen4A3BShape;
    release();
    w_ = weights;
    drafter_ = (drafter && drafter->is_loaded()) ? drafter : nullptr;
    // Auto context: everything sized before the expert cache (static indexer scores, expert slot cap) is sized as for
    // an explicit --ctx 1048576; max_ctx_ and max_kv_pages_ are set to the fitted context right after slot sizing,
    // before the page tables are allocated (step 2a).
    max_ctx_ = auto_fit.ctx ? kMaxCtxTokens : max_ctx;
    // KV auto-pick sizes the expert cache as INT8 and may switch to INT4 in step 2a.
    q4_kv_ = auto_fit.kv ? false : (q4_kv || (w_ != nullptr && w_->q4_kv));
    auto_fit_result_ = AutoFitResult{};

    if (!cuda_stream_create(stream_, err)) return false;
    if (!cuda_stream_create(copy_stream_, err)) return false;
    if (!cuda_stream_create(commit_stream_, err)) return false;
    if (!cuda_stream_create(q8_stream_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_q8_done_, err)) return false;
    {
        const char* e = std::getenv("EXTENSA_PROMO_STREAM");  // opt-in (see EXTENSA_Q8_STREAM)
        if (e != nullptr && e[0] != '\0' && std::atoi(e) != 0) {
            if (!cuda_stream_create(promo_stream_, err)) return false;
        }
    }
    if (!cuda_event_create(ev_router_, err)) return false;
    if (!cuda_event_create(ev_a_, err)) return false;
    if (!cuda_event_create(ev_b_, err)) return false;
    if (!cuda_event_create(ev_gpu_done_, err)) return false;
    if (!cuda_event_create(ev_pre_h2d_, err)) return false;
    if (!cuda_event_create(ev_combine_done_, err)) return false;
    if (!cuda_event_create(ev_promo_wait_, err)) return false;
    if (!cuda_event_create(ev_promo_batch_done_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_promo_gate_, err)) return false;
    if (!cuda_event_create(ev_promo_tail_done_, err)) return false;
    if (!cuda_event_create(ev_promo_t0_, err)) return false;
    if (!cuda_event_create(ev_promo_t1_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_pcie_dma_done_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_commit_fork_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_commit_done_, err)) return false;
    if (!cuda_event_create(ev_arm_start_, err)) return false;
    if (!cuda_event_create(ev_arm_end_, err)) return false;
    arm_probe_pending_ = false;
    arm_probe_hits_ = 0u;
    commit_pending_ = false;
    if (!decode_graphs_.init(err)) return false;
    if (!blas_.init(stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (!cuda_event_create(ps.ev_wait, err)) return false;
        if (!cuda_event_create(ps.ev_done, err)) return false;
        ps.active = false;
    }
    const uint32_t hw_threads = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    uint32_t cpu_threads = 0u;  // 0 = auto physical-core default via discover_cpu_topology()
    if (const char* env_t = std::getenv("EXTENSA_CPU_THREADS")) {
        const int v = std::atoi(env_t);
        if (v >= 1) {
            cpu_threads = std::clamp(static_cast<uint32_t>(v), 1u, hw_threads);
        }
    }
    cpu_pool_.init(cpu_threads);
    cpu_check_mode_ = 0u;
    cpu_async_ = true;
    if (const char* env_ca = std::getenv("EXTENSA_CPU_ASYNC"); env_ca && env_ca[0] == '0' && env_ca[1] == '\0') cpu_async_ = false;
    moe_det_ = true;
    if (const char* env_md = std::getenv("EXTENSA_MOE_DET"); env_md && env_md[0] == '0' && env_md[1] == '\0') moe_det_ = false;
    if (const char* env_chk = std::getenv("EXTENSA_CPU_CHECK"); env_chk && env_chk[0] != '\0') {
        const int v = std::atoi(env_chk);
        cpu_check_mode_ = (v >= 2) ? 2u : (v == 1 ? 1u : 0u);
        if (cpu_check_mode_ != 0u) std::fprintf(stderr, "[cpu_check] EXTENSA_CPU_CHECK=%u enabled (slow, sync per expert)\n", cpu_check_mode_);
    }
    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;
    // Deliverable 3: Best-effort 2 MiB Transparent Hugepages (EXTENSA_CPU_THP=1 default) on RAM expert arena.
    if (w_ != nullptr && w_->pinned_experts.host_base() != nullptr && !w_->pinned_experts.is_file_backed()) {
        (void) w_->pinned_experts.apply_cpu_thp(cpu_thp_enabled());
    }
    // Load-verified 1-bit no_subnorm_scales fast F16C scale decode stamp (~15 ms across 10,240 experts in RAM).
    // Skipped for read-only file-backed mmap expert stores AND for SC6 arenas (already scanned/stamped during SC6 pack!).
    if (w_ != nullptr && w_->pinned_experts.host_base() != nullptr && !w_->pinned_experts.is_file_backed() &&
        !w_->expert_layout.sc6 &&
        w_->pinned_experts.capacity() >= static_cast<uint64_t>(S::kTotalExperts) * slot_bytes &&
        cpu_pool_.fast_scales_enabled()) {
        ops::stamp_all_expert_scale_flags(
            w_->pinned_experts.host_base(), slot_bytes, S::kTotalExperts,
            w_->expert_layout.gate_scale_off, w_->expert_layout.gate_scale_bytes,
            w_->expert_layout.up_scale_off, w_->expert_layout.up_scale_bytes,
            w_->expert_layout.down_scale_off, w_->expert_layout.down_scale_bytes,
            w_->expert_layout.meta_off, cpu_pool_.active_threads());
    }

    // Compute exact runtime VRAM requirement (Phase 9B FP16 transposed GDN state halves 60 -> 30 MiB!).
    gdn_state_fp16_ = true;
    if (const char* env_f32 = std::getenv("EXTENSA_GDN_STATE_FP32"); env_f32 && env_f32[0] == '1' && env_f32[1] == '\0') {
        gdn_state_fp16_ = false;
    }
    const uint64_t gdn_state_elem_bytes = gdn_state_fp16_ ? sizeof(uint16_t) : sizeof(float);
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * gdn_state_elem_bytes;
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    max_kv_pages_ = std::max<uint32_t>(1u, (max_ctx_ + kernels::QsaKvView::kPageTokens - 1u) / kernels::QsaKvView::kPageTokens);
    if (max_kv_pages_ > kMaxKvPages) {
        err = "max_ctx exceeds elastic page table capacity (max 1M tokens)";
        return false;
    }

    const uint64_t gdn_state_total = S::kNumGdnLayers * align_up(gdn_state_per_layer, 256);
    const uint64_t idx_tail_total = S::kNumQsaLayers * align_up(idx_tail_per_layer, 256);
    const uint64_t small_state_total =
        S::kNumGdnLayers * align_up(gdn_hist_per_layer, 256) +
        align_up(ple_hist_bytes, 256) +
        idx_tail_total;
    const uint64_t total_state_bytes = gdn_state_total + small_state_total;
    // Phase 13A: Cap static d_idx_scores_ at <= 128K (1.03 MiB) so --ctx 524288 / 1048576 loses 0 VRAM slots on small jobs!
    // Past 128K live tokens, ensure_kv_pages() grows d_idx_scores_ lazily and reset() reclaims 100% back to static.
    const uint32_t static_idx_ctx = std::min<uint32_t>(max_ctx_, kStaticIdxScoresMaxCtx);
    const uint64_t static_idx_blocks =
        (static_cast<uint64_t>(static_idx_ctx) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    d_idx_scores_static_cap_blocks_ = static_idx_blocks + 1024u;
    const uint64_t idx_scores_bytes =
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * d_idx_scores_static_cap_blocks_ * sizeof(float), 256);
    vram_reclaim_ = vram_reclaim_enabled();
    const bool vram_reclaim_v2 = vram_reclaim_ && []() {
        if (const char* v = std::getenv("EXTENSA_VRAM_RECLAIM_V2"); v != nullptr && v[0] != '\0') {
            return std::atoi(v) != 0;
        }
        return true;
    }();
    cache_policy_v2_ = cache_policy_v2_enabled();
    {
        // EXTENSA_MOE_SKIP (opt-in, lossy): skip low-weight CPU-miss experts (moe_skip.hpp). Default off.
        MoeSkipPolicy sp;
        std::string serr;
        if (!parse_moe_skip(std::getenv("EXTENSA_MOE_SKIP"), sp, &serr)) {
            std::fprintf(stderr, "[extensa] warning: %s (MoE skip stays off)\n", serr.c_str());
            sp = MoeSkipPolicy{};
        }
        moe_skip_ = MoeSkipPolicy{};
        if (sp.enabled()) {
            if (!set_moe_skip(sp, serr)) {
                std::fprintf(stderr, "[extensa] warning: EXTENSA_MOE_SKIP: %s (MoE skip stays off)\n", serr.c_str());
            } else {
                std::fprintf(stderr, "[extensa] EXTENSA_MOE_SKIP: lossy expert skip ON (%s)\n",
                             moe_skip_describe(moe_skip_).c_str());
            }
        }
    }
    decode_pcie_min_cnt_ = 4u;
    if (const char* env_pm = std::getenv("EXTENSA_DECODE_PCIE_MIN_CNT"); env_pm && env_pm[0] != '\0') {
        const int v = std::atoi(env_pm);
        if (v >= 0 && v <= static_cast<int>(kMaxVerifyWindow)) {
            decode_pcie_min_cnt_ = static_cast<uint32_t>(v);
        }
    }
    bool will_all_vram = (w_->expert_cache_slots >= S::kTotalExperts);
    if (!will_all_vram && w_->expert_cache_vram.base() == nullptr) {
        uint64_t free_b = 0, tot_b = 0;
        std::string qerr;
        if (query_vram_usage(free_b, tot_b, qerr)) {
            const uint64_t need_all = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes + (192ull << 20);
            if (free_b >= need_all) will_all_vram = true;
        }
    }
    const uint64_t logits_bytes =
        align_up(static_cast<uint64_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize * sizeof(float), 256);
    const bool want_decode_pcie_stage = (drafter_ != nullptr && decode_pcie_min_cnt_ > 0u && !will_all_vram);
    const uint32_t max_aliased_stage_slots = static_cast<uint32_t>(logits_bytes / slot_bytes);
    // Reclaim V2: alias d_decode_pcie_stage_ inside lifetime-disjoint d_logits_ (7.58 MiB when drafter active).
    // Guaranteed disjoint from QSA Split-KV (finishes before ev_router_ sync) and lm_head (runs after L39 MoE).
    // Frees 3.38 MiB (+2 VRAM slots) AND expands decode_pcie_stage_slots_ from 2 -> 4 for free!
    const bool alias_pcie_stage_in_logits =
        want_decode_pcie_stage && vram_reclaim_v2 && (max_aliased_stage_slots >= 2u);
    decode_pcie_stage_slots_ = !want_decode_pcie_stage
                                   ? 0u
                                   : (alias_pcie_stage_in_logits
                                          ? std::min<uint32_t>(kDecodePcieStageSlots, max_aliased_stage_slots)
                                          : (vram_reclaim_ ? 2u : kDecodePcieStageSlots));
    const uint64_t pcie_stage_bytes = (decode_pcie_stage_slots_ > 0u)
        ? ((alias_pcie_stage_in_logits
                ? 0ull
                : align_up(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes, 256)) +
           6144u)
        : 0ull;
    // Stage 4 R4 + Stage 6A: Immutable conv/PLE verify replay allows V=16 without 46.6 MiB snapshot blowup,
    // and SAM V=9..16 uses fused argmax so d_logits_ stays capped at kMaxLogitsRows=8 rows!
    // Note: d_verify_gdn_conv_in_ stays sized at kMaxVerifyWindow (16) until engine_decode.cpp adopts a
    // dynamic conv stride + rare SAM V=9..16 tail-slot borrow (never risk OOB write!).
    const uint64_t verify_gdn_qkv_bytes = vram_reclaim_
        ? 0ull
        : align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256);
    const uint64_t verify_misc_bytes = vram_reclaim_v2 ? (640ull << 10) : (512ull << 10);
    const uint64_t verify_extra_bytes = drafter_ ? (
        (kMaxVerifyWindow - 1u) * align_up(idx_tail_total, 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim * sizeof(float), 256) +
        verify_gdn_qkv_bytes +
        2u * align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads * sizeof(float), 256) +
        logits_bytes +
        pcie_stage_bytes +
        verify_misc_bytes) : logits_bytes;
    // Stage 4 R2+R3+R5 + Reclaim V2: Exact scratch sizing (~4.68 MiB non-verify scratch used -> 4.875 MiB cap with >=240 KiB margin).
    const uint64_t base_scratch_bytes = vram_reclaim_v2 ? (4992ull << 10) : (6656ull << 10);
    // EXTENSA_MOE_DET: int64 accumulator of the grouped MoE down (16 x 2048 x 8 B = 256 KiB).
    const uint64_t moe_det_bytes =
        moe_det_ ? align_up(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * sizeof(unsigned long long), 256) : 0ull;
    const uint64_t scratch_bytes = base_scratch_bytes + idx_scores_bytes + verify_extra_bytes + moe_det_bytes;
    const uint64_t total_runtime = total_state_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states: contiguous GDN states, then contiguous small states (conv_hist[0..29], ple_hist, idx_tail[0..9]).
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = runtime_vram_.alloc(gdn_state_per_layer, 256);
    }
    const uint64_t gdn_layer_stride_bytes = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(static_cast<uint8_t*>(d_gdn_state_[1]) - static_cast<uint8_t*>(d_gdn_state_[0]))
        : gdn_state_per_layer;
    gdn_state_layer_stride_elems_ = gdn_layer_stride_bytes / gdn_state_elem_bytes;
    gdn_state_total_bytes_ = align_up(runtime_vram_.used(), 256);
    d_small_state_base_ = d_state_base_ + gdn_state_total_bytes_;
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_conv_hist_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_hist_per_layer, 256));
    }
    gdn_conv_layer_stride_floats_ = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(d_gdn_conv_hist_[1] - d_gdn_conv_hist_[0])
        : (gdn_hist_per_layer / sizeof(float));
    d_ple_hist_ = static_cast<float*>(runtime_vram_.alloc(ple_hist_bytes, 256));
    const uint64_t idx_tail_begin = align_up(runtime_vram_.used(), 256);
    d_idx_tail_base_ = d_state_base_ + idx_tail_begin;
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_idx_tail_[i] = static_cast<float*>(runtime_vram_.alloc(idx_tail_per_layer, 256));
        idx_tail_off_[i] = reinterpret_cast<uint8_t*>(d_idx_tail_[i]) - d_idx_tail_base_;
    }
    state_zero_bytes_ = align_up(runtime_vram_.used(), 256);
    small_state_bytes_ = state_zero_bytes_ - gdn_state_total_bytes_;
    idx_tail_total_bytes_ = state_zero_bytes_ - idx_tail_begin;

    // 1b. Phase 9A: Zero-extra-VRAM split-plane Q6_32 repack for bit-exact screened lm_head (before expert_cache_vram alloc!).
    //     Uses transient ~125 MiB scratch while free VRAM is ample, then frees immediately (0 bytes permanent overhead!).
    if (w_ != nullptr && w_->lm_head.blocks != nullptr && w_->lm_head.bf16_ref == nullptr &&
        ops::screened_lmhead_enabled() && !blas_.is_sm61()) {
        if (!ops::q6_repack_bitplane_inplace(w_->lm_head, stream_, err)) return false;
    }

    // 1c. Wave 2: Exact Clustered Cauchy-Schwarz lm_head index (~9 MiB VRAM + ~1.5 MiB scratch),
    //     allocated cleanly BEFORE w_->allocate_expert_cache() so VRAM budget accounts for it automatically!
    if (w_ != nullptr && w_->lm_head.blocks != nullptr && w_->lm_head.bf16_ref == nullptr &&
        ops::lmhead_cluster_enabled() && !blas_.is_sm61()) {
        std::string cs_path;
        if (const char* env_cs = std::getenv("EXTENSA_LMHEAD_CLUSTER_CACHE"); env_cs && env_cs[0] != '\0') {
            cs_path = env_cs;
        } else {
            const std::string pcd = default_prefix_cache_dir();
            if (!pcd.empty()) {
                std::error_code ec;
                const auto cache_parent = std::filesystem::path(pcd).parent_path();
                std::filesystem::create_directories(cache_parent, ec);
                cs_path = (cache_parent / "lmhead_cs4096.bin").string();
            }
        }
        bool loaded_cs = false;
        if (!cs_path.empty()) {
            std::string lerr;
            if (ops::q6_lmhead_cluster_load(cs_path, lmhead_cluster_idx_, lerr)) {
                if (lmhead_cluster_idx_.rows == w_->lm_head.rows &&
                    lmhead_cluster_idx_.cols == w_->lm_head.cols &&
                    lmhead_cluster_idx_.num_clusters == 4096u) {
                    loaded_cs = true;
                } else {
                    ops::q6_lmhead_cluster_free(lmhead_cluster_idx_);
                }
            }
        }
        if (!loaded_cs) {
            const auto t_cs0 = std::chrono::steady_clock::now();
            std::string berr;
            if (ops::q6_lmhead_cluster_build(w_->lm_head, 4096u, lmhead_cluster_idx_, stream_, berr,
                                             /*permute_inplace=*/false)) {
                const double cs_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cs0).count();
                if (!cs_path.empty()) {
                    std::string serr;
                    (void) ops::q6_lmhead_cluster_save(lmhead_cluster_idx_, cs_path, serr);
                }
                std::fprintf(stderr, "[extensa] lm_head clustered CS index built: C=%u (%.2f MiB VRAM, %.0f ms)\n",
                             lmhead_cluster_idx_.num_clusters,
                             static_cast<double>(lmhead_cluster_idx_.vram_bytes()) / (1024.0 * 1024.0), cs_ms);
            } else {
                std::fprintf(stderr, "[extensa] lm_head clustered CS build skipped: %s\n", berr.c_str());
            }
        }
        if (lmhead_cluster_idx_.valid()) {
            const uint64_t sb = ops::gemv_q6_lmhead_cluster_scratch_bytes(
                w_->lm_head.rows, w_->lm_head.cols, lmhead_cluster_idx_.num_clusters, kMaxLogitsRows, 64u);
            std::string serr;
            if (lmhead_cluster_scratch_vram_.init(sb, serr)) {
                if (drafter_) {
                    drafter_->set_lmhead_cluster_index(&lmhead_cluster_idx_, lmhead_cluster_scratch_vram_.base());
                }
            } else {
                ops::q6_lmhead_cluster_free(lmhead_cluster_idx_);
                std::fprintf(stderr, "[extensa] lm_head clustered CS scratch skipped: %s\n", serr.c_str());
            }
        }
    }

    // 2. Stage 4 R1: Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated!
    if (w_->expert_cache_vram.base() == nullptr && w_->pinned_experts.host_base() != nullptr) {
        uint64_t hm_mib = vram_headroom_mib;
        if (const char* env_hm = std::getenv("EXTENSA_VRAM_HEADROOM_MIB")) {
            const int v = std::atoi(env_hm);
            if (v >= 16 && v <= 1024) hm_mib = static_cast<uint64_t>(v);
        }
        if (!w_->allocate_expert_cache(max_ctx_, hm_mib << 20, err, q4_kv_)) return false;
    }

    // 2a. --ctx auto / --kv-mode auto: fit to the hot VRAM KV page cap now that the expert slot count is known. The cap
    //     is the one step 2b and the B3 release below set (compute_auto_fit / effective_vram_kv_pages), including
    //     EXTENSA_VRAM_KV_PAGES, so the advertised context is the one whose KV stays in VRAM.
    if (auto_fit.ctx || auto_fit.kv) {
        const uint32_t slots = w_->expert_cache_slots;
        const bool host_arena_released =
            slots >= S::kTotalExperts + kHostArenaReleaseSurplusSlots && w_->sc6_outlier_count == 0u &&
            w_->pinned_experts.host_base() != nullptr;
        // q4_kv_ is still false under the KV auto-pick (INT8 first).
        auto_fit_result_ = compute_auto_fit(auto_fit, slots, host_arena_released, vram_kv_pages_override_env(), q4_kv_,
                                            max_kv_pages_);
        EXTENSA_ASSERT(auto_fit_result_.slots_per_page == kv_slots_per_page());
        if (auto_fit.ctx) {
            max_kv_pages_ = auto_fit_result_.ctx_pages;
            max_ctx_ = max_kv_pages_ * kernels::QsaKvView::kPageTokens;
        } else if (auto_fit_result_.kv_int4_fallback) {
            q4_kv_ = true;
        }
        if (auto_fit.kv) w_->q4_kv = q4_kv_;
    }

    // 2b. Elastic Demand-Paged QSA KV + Compressed FP8 VRAM-resident pooled-indexer page tables
    d_kv_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    d_idx_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    kv_pages_.assign(max_kv_pages_, KvPageMeta{});
    free_idx_vram_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = w_->expert_cache_slots;
    {
        // Universal multi-GPU hot VRAM KV cap:
        // - Surplus slots above kTotalExperts (e.g. 24-32 GB RTX 5090) give 100% free VRAM KV with 0 expert evictions.
        // - On 8-16 GB cards, up to 60% of the expert pool (was 10%; see vram_kv_page_budget() for the measurements)
        //   may hold hot VRAM KV (preserving 2K attention sinks + most recent tokens); cold middle pages spill to
        //   mapped pinned RAM.
        // - EXTENSA_VRAM_KV_PAGES overrides the page count (set it to the old value to restore 10%).
        // The rule lives in effective_vram_kv_pages() so --ctx auto and the KV auto-pick (step 2a) size against the
        // same cap; the B3 surplus-only cap is applied in step 4, when the host expert arena is actually released.
        vram_kv_page_cap_ = std::min<uint32_t>(
            max_kv_pages_, effective_vram_kv_pages(w_->expert_cache_slots, kv_slots_per_page(),
                                                   /*host_arena_released=*/false, vram_kv_pages_override_env()));
        nvme_spill_enabled_ = true;
        if (const char* env_ns = std::getenv("EXTENSA_KV_NVME_SPILL")) {
            if (env_ns[0] == '0' && env_ns[1] == '\0') nvme_spill_enabled_ = false;
        }
        host_kv_page_cap_ = UINT32_MAX;  // auto: spill only when MemAvailable < 4 GiB headroom
        if (const char* env_hc = std::getenv("EXTENSA_KV_HOST_CAP_PAGES"); env_hc && env_hc[0] != '\0') {
            const int v = std::atoi(env_hc);
            if (v >= 0) host_kv_page_cap_ = static_cast<uint32_t>(v);
        }
        host_kv_pages_ = 0;
        nvme_spilled_pages_ = 0;
        nvme_next_slot_ = 0;
        nvme_page_mask_.fill(0ull);
    }

    // 3. Activation & logits scratch
    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(S::kHiddenSize * sizeof(uint16_t), 256));
    d_R_ = alloc_f32(S::kHcStreamDim);
    d_xn_ = alloc_f32(S::kHcStreamDim);
    d_hc_lo_ = alloc_f32(S::kHcLowRank);
    d_hc_gate_ = alloc_f32(S::kHcStreamDim);
    d_hc_inject_ = alloc_f32(S::kHcCount);
    d_mixed_ = alloc_f32(S::kHiddenSize);
    d_block_out_ = alloc_f32(S::kHiddenSize);

    d_ple_raw_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(S::kPleEmbedDim, 256));
    d_ple_emb_ = alloc_f32(S::kPleEmbedDim);
    d_ple_key_raw_ = alloc_f32(S::kHcStreamDim);
    d_ple_key_ = alloc_f32(S::kHcStreamDim);
    d_ple_val_ = alloc_f32(S::kHiddenSize);
    d_ple_query_ = alloc_f32(S::kHcStreamDim);
    d_ple_gated_ = alloc_f32(S::kHcStreamDim);
    d_ple_norm_ = alloc_f32(S::kHcStreamDim);

    d_gdn_qkv_in_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_qkv_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_z_ = alloc_f32(S::kGdnValDim);
    d_gdn_alpha_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_in_ = alloc_f32(S::kGdnValHeads);
    d_gdn_gate_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_ = alloc_f32(S::kGdnValHeads);
    d_gdn_attn_ = alloc_f32(S::kGdnValDim);
    d_gdn_out_ = alloc_f32(S::kGdnValDim);

    d_qsa_qfull_ = alloc_f32(S::kQsaQProjOut);
    d_qsa_k_ = alloc_f32(S::kQsaKvDim);
    d_qsa_v_ = alloc_f32(S::kQsaKvDim);
    d_qsa_q_ = alloc_f32(S::kQsaQDim);
    d_qsa_attn_ = alloc_f32(S::kQsaQDim);
    d_idx_qk_ = alloc_f32(S::kIdxProjOut);
    d_idx_scores_static_ = alloc_f32(static_cast<uint64_t>(kMaxLogitsRows) * d_idx_scores_static_cap_blocks_);
    d_idx_scores_ = d_idx_scores_static_;
    d_idx_scores_cap_blocks_ = d_idx_scores_static_cap_blocks_;
    d_idx_scores_borrowed_slots_ = 0u;
    d_idx_cells_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxVerifyWindow) * (S::kIdxBudget + 16u) * sizeof(int32_t), 256));

    d_router_logits_ = alloc_f32(S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(S::kTopK);
    d_shared_gate_ = alloc_f32(S::kSharedInter);
    d_shared_up_ = alloc_f32(S::kSharedInter);
    d_shared_inter_ = alloc_f32(S::kSharedInter);
    d_shared_out_ = alloc_f32(S::kHiddenSize);
    d_shared_gate_scalar_ = alloc_f32(4);
    d_moe_inter_ = alloc_f32(S::kTopK * S::kMoeInter);
    d_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(S::kTopK * sizeof(const uint8_t*), 256));
    d_hit_weights_ = alloc_f32(S::kTopK);
    d_cpu_moe_out_ = alloc_f32(S::kHiddenSize);
    d_miss_staging_ = nullptr;

    d_logits_ = alloc_f32(static_cast<uint64_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // Grouped GPU MoE scratch (B <= 16, topk=8 -> max 128 pairs).
    // Pack all 5 metadata arrays contiguously (6,144 B) + Stage 5B device expert map (40 KB) & hit count!
    d_b_moe_inter_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * S::kMoeInter);
    auto* d_g_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
    d_g_unique_slots_ = reinterpret_cast<const uint8_t**>(d_g_meta);
    d_g_unique_off_ = reinterpret_cast<uint32_t*>(d_g_meta + 2048u);
    d_g_unique_cnt_ = reinterpret_cast<uint32_t*>(d_g_meta + 3072u);
    d_g_pair_tok_ = reinterpret_cast<uint32_t*>(d_g_meta + 4096u);
    d_g_pair_w_ = reinterpret_cast<float*>(d_g_meta + 5120u);
    d_expert_to_slot_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTotalExperts * sizeof(int32_t), 256));
    d_num_unique_hits_ = static_cast<uint32_t*>(runtime_vram_.alloc(sizeof(uint32_t), 256));
    device_expert_map_dirty_ = true;

    // DFlash2 verify rollback buffers (Stage 4 R4: immutable GDN state + immutable conv_hist + immutable ple_hist!)
    if (drafter_) {
        idx_tail_snap_stride_bytes_ = (idx_tail_total_bytes_ + 255ull) & ~255ull;
        auto* idx_snap_base = static_cast<uint8_t*>(
            runtime_vram_.alloc(idx_tail_snap_stride_bytes_ * (kMaxVerifyWindow - 1u), 256));
        for (uint32_t t = 0; t < kMaxVerifyWindow - 1u; ++t) {
            d_verify_idx_tail_snaps_[t] = idx_snap_base + static_cast<size_t>(t) * idx_tail_snap_stride_bytes_;
        }
        d_verify_gdn_conv_in_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_verify_ple_norm_ = alloc_f32(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim);
        d_verify_gdn_qkv_ = vram_reclaim_
            ? nullptr
            : alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_gdn_conv_w_ptrs_ = static_cast<const float**>(
            runtime_vram_.alloc(static_cast<uint64_t>(S::kNumGdnLayers) * sizeof(const float*), 256));
        {
            std::array<const float*, S::kNumGdnLayers> h_conv_ptrs{};
            uint32_t gi = 0u;
            for (uint32_t l = 0u; l < S::kNumLayers && gi < S::kNumGdnLayers; ++l) {
                if (!w_->layers[l].is_qsa) h_conv_ptrs[gi++] = w_->layers[l].gdn_conv1d;
            }
            if (!cuda_copy_h2d(d_gdn_conv_w_ptrs_, h_conv_ptrs.data(), h_conv_ptrs.size() * sizeof(const float*), err)) {
                return false;
            }
        }
        d_verify_gdn_gate_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_gdn_beta_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_qsa_idx_k_ = alloc_f32(static_cast<uint64_t>(S::kNumQsaLayers) * kMaxVerifyWindow * S::kIdxHeadDim);
        d_verify_argmax_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxVerifyWindow * sizeof(int32_t), 256));
        d_verify_res_ = static_cast<kernels::VerifyAcceptResult*>(runtime_vram_.alloc(sizeof(kernels::VerifyAcceptResult), 256));
        d_verify_draft_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxDraftRows * sizeof(int32_t), 256));
        d_pen_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(int32_t), 256));
        d_pen_counts_ = static_cast<uint32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(uint32_t), 256));
        if (decode_pcie_stage_slots_ > 0u) {
            if (alias_pcie_stage_in_logits) {
                EXTENSA_ASSERT(d_logits_ != nullptr);
                EXTENSA_ASSERT(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes <= logits_bytes);
                d_decode_pcie_stage_ = reinterpret_cast<uint8_t*>(d_logits_);
            } else {
                d_decode_pcie_stage_ = static_cast<uint8_t*>(
                    runtime_vram_.alloc(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes, 256));
            }
            auto* d_p_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
            d_p_unique_slots_ = reinterpret_cast<const uint8_t**>(d_p_meta);
            d_p_unique_off_ = reinterpret_cast<uint32_t*>(d_p_meta + 2048u);
            d_p_unique_cnt_ = reinterpret_cast<uint32_t*>(d_p_meta + 3072u);
            d_p_pair_tok_ = reinterpret_cast<uint32_t*>(d_p_meta + 4096u);
            d_p_pair_w_ = reinterpret_cast<float*>(d_p_meta + 5120u);
        } else {
            d_decode_pcie_stage_ = nullptr;
            d_p_unique_slots_ = nullptr;
            d_p_unique_off_ = nullptr;
            d_p_unique_cnt_ = nullptr;
            d_p_pair_tok_ = nullptr;
            d_p_pair_w_ = nullptr;
        }
    } else {
        idx_tail_snap_stride_bytes_ = 0;
        d_verify_idx_tail_snaps_.fill(nullptr);
        d_verify_gdn_conv_in_ = nullptr;
        d_verify_ple_norm_ = nullptr;
        d_verify_gdn_qkv_ = nullptr;
        d_gdn_conv_w_ptrs_ = nullptr;
        d_verify_gdn_gate_ = nullptr;
        d_verify_gdn_beta_ = nullptr;
        d_verify_qsa_idx_k_ = nullptr;
        d_verify_argmax_ids_ = nullptr;
        d_verify_res_ = nullptr;
        d_verify_draft_ids_ = nullptr;
        d_pen_ids_ = nullptr;
        d_pen_counts_ = nullptr;
        d_decode_pcie_stage_ = nullptr;
        d_p_unique_slots_ = nullptr;
        d_p_unique_off_ = nullptr;
        d_p_unique_cnt_ = nullptr;
        d_p_pair_tok_ = nullptr;
        d_p_pair_w_ = nullptr;
    }

    // Batched chunk/verify scratch (Stage 4 R2+R5: NO permanent 32 MiB d_w_bf16_scratch_; B=16 activations!)
    d_x_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcCount);
    d_b_mixed_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_block_out_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    if (moe_det_) {
        const uint64_t acc_bytes = static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * sizeof(unsigned long long);
        d_moe_det_acc_ = static_cast<unsigned long long*>(runtime_vram_.alloc(acc_bytes, 256));
        if (!cuda_memset_zero_async(d_moe_det_acc_, acc_bytes, nullptr, err) || !cuda_sync(err)) return false;
    }
    // Keep >= 1 MiB for gemv_q6_lmhead_argmax_batch (970 KB) and topk_batch_f32 (256 KB)!
    d_b_tmp8192_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
    d_b_tmp4096_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValDim);
    d_b_tmp2048_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    // Keep >= 16,384 floats (64 KB) each for GPU repetition penalty scratch!
    d_b_tmp512_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kIdxProjOut, 16384ull));
    d_b_tmp512_b_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kQsaKvDim, 16384ull));
    d_b_tmp512_c_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kSharedInter, 16384ull));
    d_b_small_a_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kNumExperts);
    d_b_small_b_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValHeads);
    d_b_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(int32_t), 256));
    d_b_router_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    d_b_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(const uint8_t*), 256));
    d_b_hit_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    d_b_q8_pkt_ = static_cast<uint8_t*>(
        runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * (S::kHiddenSize >> 4) * 24u, 256));
    if (!d_b_q8_pkt_) {
        err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(runtime_vram_.used()) +
              ", cap=" + std::to_string(runtime_vram_.capacity()) + ")";
        return false;
    }

    // Deliverable 4: Blackwell 32 MB L2 persistence pinning (EXTENSA_L2_PIN=1 default on sm_120a).
    // Pins the contiguous hot batched activation & routing workspace [d_x_bf16_scratch_ .. runtime_vram_.used())
    // (~4.5 MiB) inside the persisting L2 partition so decode/verify activations stay L2-resident across layers!
    if (l2_pin_enabled() && stream_ != nullptr && d_x_bf16_scratch_ != nullptr) {
        const uint8_t* win_base = reinterpret_cast<const uint8_t*>(d_x_bf16_scratch_);
        const uint8_t* win_end = runtime_vram_.base() + runtime_vram_.used();
        const uint64_t win_bytes = (win_end > win_base) ? static_cast<uint64_t>(win_end - win_base) : 0ull;
        const uint64_t req_l2 = l2_pin_requested_bytes();
        if (win_bytes > 0ull && req_l2 > 0ull) {
            uint64_t actual_l2 = 0ull;
            std::string l2_err;
            if (cuda_set_persisting_l2_size(req_l2, &actual_l2, l2_err) && actual_l2 > 0ull) {
                const float hit_ratio = (win_bytes <= actual_l2)
                                            ? 1.0f
                                            : static_cast<float>(static_cast<double>(actual_l2) /
                                                                 static_cast<double>(win_bytes));
                if (!set_stream_l2_persist_window(stream_, win_base, win_bytes, hit_ratio, l2_err)) {
                    std::fprintf(stderr, "[extensa] L2 persistence window skipped: %s\n", l2_err.c_str());
                }
            }
        }
    }

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    const uint64_t pinned_total = (1ull << 20) + kPromoRing * slot_bytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    d_pinned_map_ = nullptr;
    if (const char* zc = std::getenv("EXTENSA_ZC_SMALL"); !(zc != nullptr && zc[0] == '0' && zc[1] == '\0')) {
        void* dp = nullptr;
        if (cuda_host_device_pointer(h_pinned_block_, dp)) d_pinned_map_ = static_cast<uint8_t*>(dp);
    }
    h_router_ids_ = reinterpret_cast<int32_t*>(hb);
    h_router_weights_ = reinterpret_cast<float*>(hb + 256);
    h_argmax_id_ = reinterpret_cast<int32_t*>(hb + 512);
    h_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 768);
    h_hit_weights_ = reinterpret_cast<float*>(hb + 1024);
    h_ple_fp8_ = hb + 2048;
    h_mixed_ = reinterpret_cast<float*>(hb + 4096);
    h_cpu_moe_out_ = reinterpret_cast<float*>(hb + 4096 + S::kHiddenSize * 4u);

    h_b_ids_ = reinterpret_cast<int32_t*>(hb + 32768);
    h_b_weights_ = reinterpret_cast<float*>(hb + 36864);
    h_b_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 40960);
    h_b_hit_weights_ = reinterpret_cast<float*>(hb + 45056);
    // Contiguous 6,144 B layout matching d_g_meta (1 single H2D copy per layer!)
    h_g_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 49152);                  // +0    (2048 B)
    h_g_unique_off_ = reinterpret_cast<uint32_t*>(hb + 51200);                          // +2048 (1024 B)
    h_g_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 52224);                          // +3072 (1024 B)
    h_g_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 53248);                            // +4096 (1024 B)
    h_g_pair_w_ = reinterpret_cast<float*>(hb + 54272);                                 // +5120 (1024 B)
    h_verify_res_ = reinterpret_cast<kernels::VerifyAcceptResult*>(hb + 61184);          // 256 B
    h_verify_argmax_ids_ = reinterpret_cast<int32_t*>(hb + 61440);                      // 64 B
    h_verify_draft_ids_ = reinterpret_cast<int32_t*>(hb + 61568);                       // 64 B
    h_b_ple_fp8_ = hb + 65536;                                                          // 32 KB (16 * 2048)
    h_b_emb_ = reinterpret_cast<uint16_t*>(hb + 131072);                                // 128 KB
    h_b_mixed_ = reinterpret_cast<float*>(hb + 262144);                                 // 256 KB
    h_b_cpu_out_ = reinterpret_cast<float*>(hb + 524288);                               // 256 KB
    // Contiguous 6,144 B Phase 4 PCIe-split metadata block (inside free [786432..1048576) region!)
    h_p_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 786432);                 // +0    (2048 B)
    h_p_unique_off_ = reinterpret_cast<uint32_t*>(hb + 788480);                         // +2048 (1024 B)
    h_p_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 789504);                         // +3072 (1024 B)
    h_p_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 790528);                           // +4096 (1024 B)
    h_p_pair_w_ = reinterpret_cast<float*>(hb + 791552);                                // +5120 (1024 B)
    // Phase 13A: Relocate 1,024-entry page pointer tables into free [792576..1048576) tail (0 extra pinned RAM!)
    h_kv_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 792576);                         // up to 1024 page ptrs (8192 B)
    h_idx_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 800768);                        // up to 1024 idx ptrs  (8192 B)
    // B7: GPU-quantized Q8_16 D2H packet (48 KB) + FP16 CPU partial return (64 KB) inside free [811008..925696) tail!
    h_b_q8_pkt_ = hb + 811008;                                                          // 48 KB (16 * 128 * 24 B)
    h_b_cpu_out_f16_ = reinterpret_cast<uint16_t*>(hb + 860160);                        // 64 KB (16 * 2048 * 2 B)
    h_cpu_done_flag_ = reinterpret_cast<volatile uint32_t*>(hb + 925696);              // 64 B (async CPU-expert done seq)
    h_cpu_done_flag_[0] = 0u;
    h_cpu_done_flag_[1] = 0u;
    cpu_async_seq_ = 0u;

    h_promo_bounce_ = hb + (1ull << 20);
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * slot_bytes;
    }

    // 5. Initialize VRAM expert cache (Stage 4 C1+C5+C6: indexed binary min-heap + idle-DDR5 burst, no dead slot_ref_bit_)
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(w_->expert_cache_slots, -1);
    miss_seen_bit_.assign(S::kTotalExperts, 0);
    expert_lrfu_.assign(S::kTotalExperts, 0.0f);
    expert_session_hits_.assign(S::kTotalExperts, 0.0);
    lrfu_inv_decay_ = 1.0;
    lrfu_step_counter_ = 0;
    free_slot_cursor_ = 0;
    rounds_since_prefill_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    spec_conf_thresh_ = 0.18f;
    spec_conf_override_ = false;
    if (const char* env_sc = std::getenv("EXTENSA_SPEC_CONF"); env_sc && env_sc[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env_sc, &end);
        if (end != env_sc && std::isfinite(v)) {
            spec_conf_thresh_ = std::clamp(v, 0.0f, 0.99f);
            spec_conf_override_ = true;
        }
    }
    promo_max_burst_ = 72u;
    if (const char* env_pb = std::getenv("EXTENSA_PROMO_BURST"); env_pb && env_pb[0] != '\0') {
        const int v = std::atoi(env_pb);
        if (v >= 0 && v <= 256) promo_max_burst_ = static_cast<uint32_t>(v);
    }
    slot_heap_pos_.assign(w_->expert_cache_slots, -1);
    slot_last_hit_round_.assign(w_->expert_cache_slots, 0u);
    heap_slot_.clear();
    heap_slot_.reserve(w_->expert_cache_slots);
    promo_queue_.clear();
    promo_queue_.reserve(160);
    promo_backlog_.clear();
    promo_backlog_.reserve(kMaxPromoBacklog);
    promo_queued_bit_.assign(S::kTotalExperts, 0);
    expert_last_miss_step_.assign(S::kTotalExperts, 0u);
    for (auto& log : round_layer_log_) log.valid = 0u;
    round_log_has_pending_ = false;
    round_bookkeep_counter_ = 0u;
    {
        DeviceInfo dev{};
        std::string derr;
        if (query_device_info(0, dev, derr)) {
            pcie_base_burst_ = calibrate_pcie_base_burst(dev.pcie_gen, dev.pcie_width);
            const double sm_ratio = 26.0 / static_cast<double>(std::max(8, dev.sm_count));
            gpu_base_ms_ = 0.025;
            gpu_per_hit_ms_ = std::clamp(0.0065 * sm_ratio, 0.002, 0.025);
        } else {
            pcie_base_burst_ = 18u;
            gpu_base_ms_ = 0.025;
            gpu_per_hit_ms_ = 0.0065;
        }
        // EXTENSA_PROMO_BASE=<n> (sweeps): steady-state promotions per round before the miss-rate multipliers.
        if (const char* env_b = std::getenv("EXTENSA_PROMO_BASE"); env_b && env_b[0] != '\0') {
            const int v = std::atoi(env_b);
            if (v >= 1 && v <= 72) pcie_base_burst_ = static_cast<uint32_t>(v);
        }
    }
    pending_round_promos_.clear();
    in_place_round_promos_.clear();
    pending_tail_promos_.clear();
    promo_deferred_.clear();
    promo_deferred_pos_ = 0u;
    promo_batch_event_pending_ = false;
    // EXTENSA_PROMO_GATE=<k>: layer-gated promotion DMA, at least k copies (default 2) after each verify layer's MoE
    // combine (0 = off: all copies at the round-end flush, as before). EXTENSA_PROMO_GATE_HEAD=<n> copies still go at
    // the flush (default 16, run during the draft); the rest are spread evenly up to layer EXTENSA_PROMO_GATE_LAST (31).
    promo_gate_k_ = 2u;
    if (const char* v = std::getenv("EXTENSA_PROMO_GATE"); v != nullptr && v[0] != '\0') {
        const int k = std::atoi(v);
        if (k >= 0 && k <= 64) promo_gate_k_ = static_cast<uint32_t>(k);
    }
    promo_gate_head_ = 16u;
    if (const char* v = std::getenv("EXTENSA_PROMO_GATE_HEAD"); v != nullptr && v[0] != '\0') {
        const int k = std::atoi(v);
        if (k >= 0 && k <= 256) promo_gate_head_ = static_cast<uint32_t>(k);
    }
    promo_gate_last_layer_ = 31u;
    if (const char* v = std::getenv("EXTENSA_PROMO_GATE_LAST"); v != nullptr && v[0] != '\0') {
        const int k = std::atoi(v);
        if (k >= 0 && k < static_cast<int>(S::kNumLayers)) promo_gate_last_layer_ = static_cast<uint32_t>(k);
    }
    // EXTENSA_PROMO_GATE_MIN_CTX=<tokens>: gate only once the context holds at least this many tokens (default 98304;
    // 0 = always). Gate-active rounds were 4.2% slower at 64K and 2.6-4.6% faster at 128K-max; probably the next
    // layer's pre-MoE work is too short at small contexts to hide the gated copies queued ahead of its activation D2H
    // on copy_stream_ (reports/LOOKAHEAD.md).
    promo_gate_min_ctx_ = 98304u;
    if (const char* v = std::getenv("EXTENSA_PROMO_GATE_MIN_CTX"); v != nullptr && v[0] != '\0') {
        const long k = std::atol(v);
        if (k >= 0) promo_gate_min_ctx_ = static_cast<uint32_t>(k);
    }
    promo_dummy_n_ = 0u;
    if (const char* v = std::getenv("EXTENSA_PROMO_DUMMY"); v != nullptr && v[0] != '\0') {
        const int k = std::atoi(v);
        if (k > 0 && k <= 256) promo_dummy_n_ = static_cast<uint32_t>(k);
    }
    promo_dummy_every_ = 1u;
    if (const char* v = std::getenv("EXTENSA_PROMO_DUMMY_EVERY"); v != nullptr && v[0] != '\0') {
        const int k = std::atoi(v);
        if (k >= 1 && k <= 64) promo_dummy_every_ = static_cast<uint32_t>(k);
    }
    if (promo_dummy_n_ > 0u && d_promo_dummy_ == nullptr) {
        void* p = nullptr;
        std::string derr;
        if (cuda_malloc_dev(&p, slot_bytes, derr)) {
            d_promo_dummy_ = static_cast<uint8_t*>(p);
        } else {
            promo_dummy_n_ = 0u;
        }
    }
    in_place_round_promos_.reserve(64);

    if (w_->expert_cache_slots >= S::kTotalExperts && w_->pinned_experts.host_base() != nullptr) {
        const uint64_t total_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes;
        const bool was_file_backed = w_->pinned_experts.is_file_backed();
        if (was_file_backed) {
            // Chunked readahead + upload so a 24+ GB GPU + 16 GB RAM host avoids 4 KiB MADV_RANDOM faults.
            const uint64_t chunk_bytes = 32ull * slot_bytes;
            for (uint64_t off = 0; off < total_exp_bytes; off += chunk_bytes) {
                const uint64_t cur = std::min(chunk_bytes, total_exp_bytes - off);
                w_->pinned_experts.advise_willneed(off, cur);
                if (off + cur < total_exp_bytes) {
                    w_->pinned_experts.advise_willneed(off + cur, std::min(chunk_bytes, total_exp_bytes - (off + cur)));
                }
                if (!cuda_copy_h2d(w_->expert_cache_vram.base() + off, w_->pinned_experts.host_base() + off, cur, err)) {
                    return false;
                }
            }
            // Drop duplicate OS page cache for all VRAM-resident experts.
            w_->pinned_experts.advise_dontneed(0ull, total_exp_bytes);
        } else if (!w_->pinned_experts.copy_h2d(w_->expert_cache_vram.base(), 0ull, total_exp_bytes, err)) {
            return false;
        }
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            if (w_->is_expert_cpu_only(gid)) {
                // Rare SC6 outlier expert (span > 63): keep CPU-only with full 8-bit side table (0.0000 KLD).
                expert_to_slot_[gid] = -1;
                slot_to_expert_[gid] = -1;
            } else {
                expert_to_slot_[gid] = static_cast<int32_t>(gid);
                slot_to_expert_[gid] = static_cast<int32_t>(gid);
            }
        }
        free_slot_cursor_ = S::kTotalExperts;
        if (d_expert_to_slot_ != nullptr) {
            if (!cuda_copy_h2d(d_expert_to_slot_, expert_to_slot_.data(), S::kTotalExperts * sizeof(int32_t), err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        heap_rebuild();
        // B3: On 32+ GB GPUs with >= 1,024 surplus slots above all 10,240 experts, release the 16.88 GiB host
        // expert arena immediately after VRAM upload and cap VRAM KV pages to surplus slots so resident experts
        // are never evicted without host backing. (Keep host arena alive if any rare SC6 cpu-only outliers exist.)
        // Step 2a predicts this cap for --ctx auto / --kv-mode auto (same condition).
        if (w_->expert_cache_slots >= S::kTotalExperts + kHostArenaReleaseSurplusSlots && w_->sc6_outlier_count == 0u) {
            const uint32_t slots_pp = kv_slots_per_page();
            const uint32_t surplus_pages = (w_->expert_cache_slots - S::kTotalExperts) / slots_pp;
            vram_kv_page_cap_ = std::min<uint32_t>(vram_kv_page_cap_, surplus_pages);
            w_->pinned_experts.release();
        }
    }

    // 5b. Initialize Stage 6A Zero-VRAM O(1) Online Suffix Automaton (SAM)
    ngram_clear();

    // 5c. Opt-in zero-copy Vulkan iGPU co-processor (EXTENSA_IGPU=1) sharing pinned_experts DDR5.
    //     Default OFF: on Arrow Lake 255H + 2 MiB THP, Stage 5 14-core AVX-VNNI runs ~178 us/layer
    //     vs Vulkan's ~158 us submit RTT + shared package TDP + 16.88 GiB iGPU TLB walk; kept opt-in
    //     for low-CPU-load mode (EXTENSA_IGPU=1 EXTENSA_IGPU_FRAC=1.0) and larger unified iGPUs (e.g. Strix Halo).
    igpu_enabled_ = false;
    igpu_min_u_ = 8u;
    igpu_frac_ = 0.45f;
    {
        bool want_igpu = false;
        if (const char* env_ig = std::getenv("EXTENSA_IGPU")) {
            want_igpu = (std::atoi(env_ig) != 0);
        }
        if (const char* env_mu = std::getenv("EXTENSA_IGPU_MIN_U")) {
            const int v = std::atoi(env_mu);
            if (v >= 2 && v <= 64) igpu_min_u_ = static_cast<uint32_t>(v);
        }
        if (const char* env_fr = std::getenv("EXTENSA_IGPU_FRAC")) {
            const float f = static_cast<float>(std::atof(env_fr));
            if (f > 0.05f && f <= 1.0f) igpu_frac_ = f;
        }
        // VK_EXT_external_memory_host imports anonymous host RAM; a file-backed expert store cannot be imported.
        if (want_igpu && w_->pinned_experts.is_file_backed()) {
            std::fprintf(stderr, "[extensa] iGPU MoE co-processor disabled: not supported with --expert-store mmap\n");
            want_igpu = false;
        }
        if (want_igpu && w_->pinned_experts.host_base() != nullptr && w_->expert_cache_slots < S::kTotalExperts) {
            std::string igpu_info;
            if (vk_igpu_.init(w_->pinned_experts.host_base(), w_->pinned_experts.capacity(), igpu_info)) {
                igpu_enabled_ = true;
                std::fprintf(stderr, "[extensa] iGPU MoE co-processor: %s (min_u=%u, frac=%.2f)\n",
                             igpu_info.c_str(), igpu_min_u_, igpu_frac_);
            }
        }
    }

    // 6. Initialize direct-mapped in-RAM PLE row cache (64 MiB default on >= 24 GiB RAM, else 8 MiB; 1..256 MiB power-of-2)
    uint32_t req_ple_mb = ple_cache_mb;
    if (req_ple_mb == 0u) {
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        req_ple_mb = default_ple_cache_mb_for_host_ram(mem_tot);
        if (const char* env_ple = std::getenv("EXTENSA_PLE_CACHE_MB"); env_ple && env_ple[0] != '\0') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env_ple, &end, 10);
            if (end != env_ple && *end == '\0' && v >= 1ul) {
                req_ple_mb = static_cast<uint32_t>(std::min<unsigned long>(v, PleCacheLayout::kMaxMb));
            }
        }
    }
    ple_cache_layout_ = compute_ple_cache_layout(req_ple_mb);
    ple_cache_tags_.assign(ple_cache_layout_.entries, UINT64_MAX);
    ple_cache_data_.resize(static_cast<size_t>(ple_cache_layout_.entries) * S::kPleRowDim);

    // 7. Initialize Vision config metadata (0 VRAM / 0 weight RAM until first image is processed)
    if (!w_->model_dir.empty()) {
        std::string verr;
        if (!vision_.init(w_->model_dir, verr)) {
            std::fprintf(stderr, "[extensa] vision config warning: %s\n", verr.c_str());
        }
    }

    return reset(err);
}

bool Qwen4Engine::wait_commit_on_stream(std::string& err) {
    if (!commit_pending_) return true;
    if (!cuda_stream_wait_event(stream_, ev_commit_done_, err)) return false;
    commit_pending_ = false;
    return true;
}

bool Qwen4Engine::sync_commit_stream(std::string& err) {
    if (!commit_stream_) {
        commit_pending_ = false;
        return true;
    }
    if (!cuda_stream_sync(commit_stream_, err)) return false;
    commit_pending_ = false;
    return true;
}

void Qwen4Engine::trim_host_kv_pool(uint32_t keep_pages) {
    while (free_host_kv_pool_.size() > keep_pages) {
        if (free_host_kv_pool_.back().first) {
            cuda_free_pinned_small(free_host_kv_pool_.back().first);
        }
        free_host_kv_pool_.pop_back();
    }
}

namespace {
bool dynamic_pin_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("EXTENSA_DYNAMIC_PIN");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
}  // namespace

// Dynamic pinning (Windows): WDDM caps GPU-visible pinned memory at the "shared GPU memory" size, so a refused KV/prefill
// pinned allocation gives back the highest registered expert slab (experts then stream from pageable RAM, which the unpinned tail
// already supports) and retries.
bool Qwen4Engine::unpin_one_expert_slab() {
    if (!dynamic_pin_enabled() || w_ == nullptr) return false;
    PinnedArena& pa = w_->pinned_experts;
    if (pa.pinned_slab_count() == 0u) return false;
    std::string serr;
    if (!cuda_sync(serr)) return false;  // every stream that may DMA from the slab (stream_, copy_stream_, commit_stream_)
    if (!pa.unpin_last_slab()) return false;
    std::fprintf(stderr, "[extensa] dynamic-pin: released 1 expert slab, %.2f GiB pinned (%u slabs) after refused pinned alloc\n",
                 static_cast<double>(pa.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0), pa.pinned_slab_count());
    return true;
}

void Qwen4Engine::repin_expert_slabs(const char* why) {
    if (!dynamic_pin_enabled() || w_ == nullptr || w_->pinned_experts.released_slab_count() == 0u) return;
    PinnedArena& pa = w_->pinned_experts;
    std::string serr;
    if (!cuda_sync(serr)) return;
    const uint32_t n = pa.repin_released_slabs();
    if (n > 0u) {
        std::fprintf(stderr, "[extensa] dynamic-pin: re-pinned %u expert slab(s) (%s), %.2f GiB pinned (%u slabs, %u still released)\n",
                     n, why, static_cast<double>(pa.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0), pa.pinned_slab_count(),
                     pa.released_slab_count());
    }
}

bool Qwen4Engine::alloc_pinned_mapped_dyn(void*& host, void*& dev, uint64_t bytes, std::string& err) {
    while (true) {
        if (cuda_alloc_pinned_mapped(host, dev, bytes, err)) return true;
        if (!unpin_one_expert_slab()) return false;
    }
}

bool Qwen4Engine::set_moe_skip(const MoeSkipPolicy& p, std::string& err) {
    if (p.enabled() && p.subst && h_skip_logits_ == nullptr) {
        void* h = nullptr;
        void* d = nullptr;
        if (!alloc_pinned_mapped_dyn(h, d, static_cast<uint64_t>(kMaxVerifyWindow) * 256u * sizeof(float), err)) return false;
        h_skip_logits_ = static_cast<float*>(h);
        d_skip_logits_ = d;
    }
    moe_skip_ = p;
    return true;
}

bool Qwen4Engine::alloc_pinned_small_dyn(void*& host, uint64_t bytes, std::string& err) {
    while (true) {
        if (cuda_alloc_pinned_small(host, bytes, err)) return true;
        if (!unpin_one_expert_slab()) return false;
    }
}

bool Qwen4Engine::open_nvme_spill_file(std::string& err) {
#ifdef _WIN32
    if (nvme_spill_handle_ != nullptr) return true;
#else
    if (nvme_spill_fd_ >= 0) return true;
#endif
    std::string dir;
    if (const char* env_dir = std::getenv("EXTENSA_KV_SPILL_DIR"); env_dir && env_dir[0] != '\0') {
        dir = env_dir;
    } else if (disk_cache_.enabled() && !disk_cache_.cache_dir().empty()) {
        dir = disk_cache_.cache_dir();
    } else {
        const std::string pcd = default_prefix_cache_dir();
        if (!pcd.empty()) {
            dir = (std::filesystem::path(pcd).parent_path() / "kv-spill").string();
        } else {
            std::error_code ec;
#ifdef _WIN32
            dir = (std::filesystem::temp_directory_path(ec) / "extensa-kv-spill").string();
#else
            dir = (std::filesystem::temp_directory_path(ec) /
                   ("extensa-kv-spill-" + std::to_string(::geteuid()))).string();
#endif
        }
    }
    if (dir.empty()) {
        err = "cannot resolve NVMe KV spill directory (set EXTENSA_KV_SPILL_DIR)";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "cannot create NVMe KV spill directory '" + dir + "': " + ec.message();
        return false;
    }
#ifndef _WIN32
    {
        struct stat dst{};
        if (::lstat(dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
            err = "NVMe KV spill directory '" + dir + "' is not a directory owned by current user";
            return false;
        }
        (void) ::chmod(dir.c_str(), 0700);
    }
#endif
    uint64_t avail_disk = 0;
    if (query_free_disk_bytes_for_path(dir, avail_disk) &&
        avail_disk < kNvmeKvSpillMinFreeDiskBytes + kv_page_bytes()) {
        err = "insufficient free disk space for NVMe cold-KV spill (need >= 4 GiB headroom in " + dir + ")";
        return false;
    }

    static std::atomic<uint64_t> s_spill_seq{0};
    const uint64_t seq = ++s_spill_seq;
    const std::string fname =
        "extensa-kv-spill-" + std::to_string(compat::current_pid()) + "-" + std::to_string(seq) + ".tmp";
    const std::string path = (std::filesystem::path(dir) / fname).string();

#ifdef _WIN32
    HANDLE h = ::CreateFileA(path.c_str(),
                             GENERIC_READ | GENERIC_WRITE,
                             0,
                             nullptr,
                             CREATE_NEW,
                             FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot create NVMe KV spill file '" + path + "': " + compat::win32_error_string(::GetLastError());
        return false;
    }
    nvme_spill_handle_ = static_cast<void*>(h);
#else
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create NVMe KV spill file '" + path + "': " + std::strerror(errno);
        return false;
    }
    (void) ::unlink(path.c_str());  // Crash-safe: OS reclaims space automatically on close or process exit.
    nvme_spill_fd_ = fd;
#endif
    nvme_spill_dir_ = dir;
    return true;
}

void Qwen4Engine::close_nvme_spill_file() {
#ifdef _WIN32
    if (nvme_spill_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(nvme_spill_handle_));
        nvme_spill_handle_ = nullptr;
    }
#else
    if (nvme_spill_fd_ >= 0) {
        ::close(nvme_spill_fd_);
        nvme_spill_fd_ = -1;
    }
#endif
    nvme_spill_dir_.clear();
}

bool Qwen4Engine::write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t done = 0u;
#ifdef _WIN32
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD written = 0;
        if (!::WriteFile(h, p + done, chunk, &written, &ov) || written == 0) {
            err = "NVMe KV spill WriteFile failed: " + compat::win32_error_string(::GetLastError());
            return false;
        }
        done += written;
    }
#else
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    while (done < nbytes) {
        const ssize_t w = ::pwrite(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            err = std::string("NVMe KV spill pwrite failed: ") + std::strerror(w < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(w);
    }
#endif
    return true;
}

bool Qwen4Engine::read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
#ifdef _WIN32
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD rd = 0;
        if (!::ReadFile(h, p + done, chunk, &rd, &ov) || rd == 0) {
            err = "NVMe KV spill ReadFile failed: " + compat::win32_error_string(::GetLastError());
            return false;
        }
        done += rd;
    }
#else
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    while (done < nbytes) {
        const ssize_t r = ::pread(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            err = std::string("NVMe KV spill pread failed: ") + std::strerror(r < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
#endif
    return true;
}

bool Qwen4Engine::alloc_nvme_stage_chunk(std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const uint64_t chunk_bytes = static_cast<uint64_t>(kPadLayers + kNvmeStageChunkSlots) * layer_stride;
    void* hp = nullptr;
    void* dp = nullptr;
    if (!cuda_alloc_pinned_mapped(hp, dp, chunk_bytes, err)) return false;
    auto* h_base = static_cast<uint8_t*>(hp);
    auto* d_base = static_cast<uint8_t*>(dp);
    nvme_stage_chunks_.push_back(NvmeStageChunk{hp, d_base, layer_stride});
    nvme_stage_slots_.reserve(nvme_stage_slots_.size() + kNvmeStageChunkSlots);
    for (uint32_t i = 0u; i < kNvmeStageChunkSlots; ++i) {
        NvmeStageSlot sl;
        sl.host_ptr = h_base + static_cast<size_t>(kPadLayers + i) * layer_stride;
        sl.chunk_dev_base = d_base;
        sl.local_idx = i;
        nvme_stage_slots_.push_back(sl);
    }
    return true;
}

void Qwen4Engine::release_nvme_stage_chunks() {
    for (auto& ch : nvme_stage_chunks_) {
        if (ch.host_ptr) {
            cuda_free_pinned_small(ch.host_ptr);
            ch.host_ptr = nullptr;
        }
    }
    nvme_stage_chunks_.clear();
    nvme_stage_slots_.clear();
    std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    nvme_lru_tick_ = 0;
    nvme_stage_gen_ = 0;
}

bool Qwen4Engine::stage_nvme_kv_pages(uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool /*compact_blocks*/,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    if (nvme_spilled_pages_ == 0u) return true;
    EXTENSA_ASSERT(qsa_layer < S::kNumQsaLayers);

    uint64_t needed_mask[16]{};
    if (d_cells != nullptr && count > 0u) {
        if (h_nvme_cells_buf_.size() < count) h_nvme_cells_buf_.resize(count);
        if (!cuda_copy_d2h_async(h_nvme_cells_buf_.data(), d_cells,
                                 static_cast<uint64_t>(count) * sizeof(int32_t), stream_, err)) {
            return false;
        }
        if (!cuda_stream_sync(stream_, err)) return false;
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t cell = h_nvme_cells_buf_[i];
            if (cell < 0) continue;
            const uint32_t tok = static_cast<uint32_t>(cell);
            if (tok > max_token_pos) continue;
            const uint32_t pid = tok >> KV::kPageShift;
            if (pid < allocated_kv_pages_) {
                needed_mask[pid >> 6] |= (1ull << (pid & 63u));
            }
        }
        // Always include the causal tail page in case sparse attention attends directly to trailing tokens.
        const uint32_t tail_pid = max_token_pos >> KV::kPageShift;
        if (tail_pid < allocated_kv_pages_) {
            needed_mask[tail_pid >> 6] |= (1ull << (tail_pid & 63u));
        }
    } else {
        if (!cuda_stream_sync(stream_, err)) return false;
        const uint32_t max_pid = std::min<uint32_t>(allocated_kv_pages_, (max_token_pos >> KV::kPageShift) + 1u);
        for (uint32_t pid = 0u; pid < max_pid; ++pid) {
            needed_mask[pid >> 6] |= (1ull << (pid & 63u));
        }
    }

    uint32_t needed_pages[kMaxKvPages];
    uint32_t n_needed = 0u;
    for (uint32_t w = 0u; w < 16u; ++w) {
        uint64_t m = needed_mask[w] & nvme_page_mask_[w];
        while (m != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            const uint32_t pid = (w << 6) + bit;
            if (pid < allocated_kv_pages_) {
                needed_pages[n_needed++] = pid;
            }
            m &= (m - 1ull);
        }
    }
    if (n_needed == 0u) return true;

    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const size_t map_size = static_cast<size_t>(max_kv_pages_) * S::kNumQsaLayers;
    if (nvme_page_layer_to_slot_.size() != map_size) {
        nvme_page_layer_to_slot_.assign(map_size, -1);
    }

    ++nvme_stage_gen_;
    uint32_t miss_pages[kMaxKvPages];
    uint32_t n_miss = 0u;
    for (uint32_t i = 0u; i < n_needed; ++i) {
        const uint32_t pid = needed_pages[i];
        const size_t key = static_cast<size_t>(pid) * S::kNumQsaLayers + qsa_layer;
        const int32_t s_idx = nvme_page_layer_to_slot_[key];
        if (s_idx >= 0) {
            auto& sl = nvme_stage_slots_[static_cast<size_t>(s_idx)];
            sl.pinned_gen = nvme_stage_gen_;
            sl.last_used = ++nvme_lru_tick_;
            h_kv_page_ptrs_[pid] =
                sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
        } else {
            miss_pages[n_miss++] = pid;
        }
    }

    while (nvme_stage_slots_.size() < n_needed) {
        if (!alloc_nvme_stage_chunk(err)) return false;
    }

    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t pid = miss_pages[m];
        int32_t victim_idx = -1;
        uint64_t best_tick = UINT64_MAX;
        for (size_t s = 0u; s < nvme_stage_slots_.size(); ++s) {
            const auto& sl = nvme_stage_slots_[s];
            if (sl.page_id < 0) {
                victim_idx = static_cast<int32_t>(s);
                break;
            }
            if (sl.pinned_gen != nvme_stage_gen_ && sl.last_used < best_tick) {
                best_tick = sl.last_used;
                victim_idx = static_cast<int32_t>(s);
            }
        }
        EXTENSA_ASSERT(victim_idx >= 0);
        auto& sl = nvme_stage_slots_[static_cast<size_t>(victim_idx)];
        if (sl.page_id >= 0) {
            const size_t old_key =
                static_cast<size_t>(sl.page_id) * S::kNumQsaLayers + static_cast<size_t>(sl.qsa_layer);
            nvme_page_layer_to_slot_[old_key] = -1;
            if (sl.qsa_layer == static_cast<int32_t>(qsa_layer) &&
                static_cast<uint32_t>(sl.page_id) < allocated_kv_pages_ &&
                kv_pages_[static_cast<size_t>(sl.page_id)].nvme_slot >= 0) {
                h_kv_page_ptrs_[sl.page_id] = nullptr;
            }
        }
        const int32_t nvme_slot = kv_pages_[pid].nvme_slot;
        EXTENSA_ASSERT(nvme_slot >= 0);
        const uint64_t file_off =
            static_cast<uint64_t>(nvme_slot) * page_bytes + static_cast<uint64_t>(qsa_layer) * layer_stride;
        if (!read_nvme_spill_bytes(file_off, sl.host_ptr, layer_stride, err)) return false;
        sl.page_id = static_cast<int32_t>(pid);
        sl.qsa_layer = static_cast<int32_t>(qsa_layer);
        sl.pinned_gen = nvme_stage_gen_;
        sl.last_used = ++nvme_lru_tick_;
        nvme_page_layer_to_slot_[static_cast<size_t>(pid) * S::kNumQsaLayers + qsa_layer] = victim_idx;
        h_kv_page_ptrs_[pid] =
            sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
        ++stats_.nvme_kv_page_reads;
    }

    return cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                               static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err);
}

bool Qwen4Engine::read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < allocated_kv_pages_);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = kv_pages_[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_d2h_async(dst, pm.dev_ptr, page_bytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(dst, pm.host_ptr, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!read_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, dst, page_bytes, err)) {
            return false;
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            uint8_t* dst_idx = dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
        }
        return cuda_stream_sync(stream_, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        const auto* idx_src = static_cast<const uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        idx_src + static_cast<size_t>(ql) * idx_layer_stride,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

bool Qwen4Engine::write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < allocated_kv_pages_);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = kv_pages_[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_h2d_async(pm.dev_ptr, src, page_bytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(pm.host_ptr, src, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!write_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, src, page_bytes, err)) {
            return false;
        }
        // Invalidate any cached staging slots for this page
        if (nvme_page_layer_to_slot_.size() == static_cast<size_t>(max_kv_pages_) * S::kNumQsaLayers) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const size_t key = static_cast<size_t>(page_idx) * S::kNumQsaLayers + ql;
                const int32_t s = nvme_page_layer_to_slot_[key];
                if (s >= 0) {
                    nvme_stage_slots_[static_cast<size_t>(s)].page_id = -1;
                    nvme_stage_slots_[static_cast<size_t>(s)].qsa_layer = -1;
                    nvme_page_layer_to_slot_[key] = -1;
                }
            }
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = src + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            uint8_t* dst_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            if (!cuda_copy_h2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
        }
        return cuda_stream_sync(stream_, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        auto* idx_dst = static_cast<uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                        src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

bool Qwen4Engine::ensure_kv_pages(uint32_t needed_tokens, std::string& err, bool allow_spill_unwritten) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    if (needed_pages <= allocated_kv_pages_) return true;
    if (needed_pages > max_kv_pages_) {
        err = "KV page request exceeds max_ctx";
        return false;
    }
    // Dynamic pinning: a context that fits the VRAM KV window needs no pinned KV pages, so take released
    // expert slabs back (drop idle pooled host KV pages first; none are in use while host_kv_pages_ == 0).
    if (w_ != nullptr && w_->pinned_experts.released_slab_count() > 0u && host_kv_pages_ == 0u &&
        needed_pages <= vram_kv_page_cap_) {
        trim_host_kv_pool(0u);
        repin_expert_slabs("short context");
    }

    // Drain any in-flight overlapped state commit & LRFU promotions before mutating KV pages or tail expert slots!
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!sync_copy_streams(err)) return false;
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

    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint32_t slots_per_page = kv_slots_per_page();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const uint64_t idx_page_bytes = kv_idx_page_bytes();
    const uint32_t idx_pages_per_chunk = kv_idx_pages_per_chunk();
    const uint32_t idx_slots_per_chunk = kv_idx_slots_per_chunk();

    // Phase 13A: Lazy d_idx_scores_ growth ONLY when live context crosses static 128K cap (0 small-job VRAM tax!).
    const uint64_t needed_score_blocks =
        static_cast<uint64_t>(needed_pages) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
    if (needed_score_blocks > d_idx_scores_cap_blocks_) {
        if (!cuda_stream_sync(stream_, err)) return false;
        const uint64_t full_blocks =
            static_cast<uint64_t>(max_kv_pages_) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
        const uint64_t need_bytes =
            align_up(static_cast<uint64_t>(kMaxLogitsRows) * full_blocks * sizeof(float), 256);
        const uint64_t slot_bytes = w_->expert_layout.slot_bytes;
        const uint32_t need_slots =
            static_cast<uint32_t>((need_bytes + slot_bytes - 1ull) / slot_bytes);
        const uint32_t min_keep = (w_->expert_cache_slots >= 2600u) ? 2400u : 64u;
        if (cache_base != nullptr && active_expert_slots_ >= min_keep + need_slots) {
            const uint32_t new_active = active_expert_slots_ - need_slots;
            for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
                heap_remove(s);
                const int32_t old_gid = slot_to_expert_[s];
                if (old_gid >= 0) {
                    expert_to_slot_[old_gid] = -1;
                    slot_to_expert_[s] = -1;
                    device_expert_map_dirty_ = true;
                }
            }
            active_expert_slots_ = new_active;
            if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;
            if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
                deferred_active_slots_ = 0xFFFFFFFFu;
            }
            d_idx_scores_ =
                reinterpret_cast<float*>(cache_base + static_cast<uint64_t>(new_active) * slot_bytes);
            d_idx_scores_cap_blocks_ = full_blocks;
            d_idx_scores_borrowed_slots_ = need_slots;
        } else {
            idx_scores_dyn_vram_.release();
            if (!idx_scores_dyn_vram_.init(need_bytes, err)) return false;
            d_idx_scores_ = reinterpret_cast<float*>(idx_scores_dyn_vram_.base());
            d_idx_scores_cap_blocks_ = full_blocks;
            d_idx_scores_borrowed_slots_ = 0u;
        }
    }

    // Demand-paged compact VRAM pooled-indexer page allocator (1 slot -> 5 x 0.32 MiB FP8 idx pages!).
    // Only carves VRAM when a cold KV page spills past vram_kv_page_cap_, keeping 100% of indexer scans in GDDR7!
    auto alloc_vram_idx_page = [&]() -> uint8_t* {
        if (!free_idx_vram_pool_.empty()) {
            uint8_t* ptr = free_idx_vram_pool_.back();
            free_idx_vram_pool_.pop_back();
            return ptr;
        }
        const uint32_t min_keep = (w_->expert_cache_slots >= 2600u) ? 2400u : 64u;
        if (cache_base == nullptr || active_expert_slots_ < min_keep + idx_slots_per_chunk) return nullptr;
        const uint32_t new_active = active_expert_slots_ - idx_slots_per_chunk;
        for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
            heap_remove(s);
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
                device_expert_map_dirty_ = true;
            }
        }
        active_expert_slots_ = new_active;
        if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;
        if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
            deferred_active_slots_ = 0xFFFFFFFFu;
        }
        uint8_t* chunk_base = cache_base + static_cast<uint64_t>(new_active) * w_->expert_layout.slot_bytes;
        for (uint32_t k = idx_pages_per_chunk - 1u; k >= 1u; --k) {
            free_idx_vram_pool_.push_back(chunk_base + static_cast<uint64_t>(k) * idx_page_bytes);
        }
        return chunk_base;
    };

    auto check_nvme_disk_headroom = [&]() -> bool {
        if (nvme_spill_dir_.empty()) return true;
        uint64_t avail_disk = 0;
        if (query_free_disk_bytes_for_path(nvme_spill_dir_, avail_disk) &&
            avail_disk < kNvmeKvSpillMinFreeDiskBytes + page_bytes) {
            err = "insufficient free disk space for NVMe cold-KV spill (< 4 GiB headroom in " + nvme_spill_dir_ + ")";
            return false;
        }
        return true;
    };

    // Ensure device page pointer tables stay synchronized even if a later iteration fails mid-loop.
    bool ptrs_dirty = false;
    auto sync_ptrs_best_effort = [&]() {
        if (!ptrs_dirty || allocated_kv_pages_ == 0u) return;
        std::string ignore_err;
        (void) cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                                   static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, ignore_err);
        (void) cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                                   static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, ignore_err);
        ptrs_dirty = false;
    };
    struct PtrSyncGuard {
        decltype(sync_ptrs_best_effort)& fn;
        ~PtrSyncGuard() { fn(); }
    } ptr_sync_guard{sync_ptrs_best_effort};

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t p = allocated_kv_pages_;
        if (cache_base != nullptr && vram_kv_pages_ < vram_kv_page_cap_ &&
            active_expert_slots_ >= slots_per_page + 16u) {
            const uint32_t new_active = active_expert_slots_ - slots_per_page;
            for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
                heap_remove(s);
                const int32_t old_gid = slot_to_expert_[s];
                if (old_gid >= 0) {
                    expert_to_slot_[old_gid] = -1;
                    slot_to_expert_[s] = -1;
                    device_expert_map_dirty_ = true;
                }
            }
            active_expert_slots_ = new_active;
            if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;
            if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
                deferred_active_slots_ = 0xFFFFFFFFu;
            }

            uint8_t* dev_p = cache_base + static_cast<uint64_t>(new_active) * w_->expert_layout.slot_bytes;
            kv_pages_[p] = KvPageMeta{true, vram_kv_pages_, nullptr, dev_p, nullptr, nullptr, -1};
            ++vram_kv_pages_;
            h_kv_page_ptrs_[p] = dev_p;
            h_idx_page_ptrs_[p] = nullptr;
        } else {
            // Sliding hot VRAM KV window: spill the oldest non-sink VRAM page (preserving pages 0..1 = first 2K
            // attention sinks + most recent tokens in GDDR7!) to GPU-mapped pinned host RAM and reuse its VRAM slab,
            // while keeping its ~0.32 MiB compressed FP8 pooled QSA indexer keys resident in GDDR7 VRAM!
            int32_t cold = -1;
            const uint32_t start_idx = (vram_kv_page_cap_ > 2u) ? 2u : 0u;
            for (uint32_t i = start_idx; i < allocated_kv_pages_; ++i) {
                if (kv_pages_[i].in_vram) {
                    cold = static_cast<int32_t>(i);
                    break;
                }
            }

            // Phase 13A: Cold-KV NVMe spill tier (ONLY activates when host_kv_pages_ hits explicit cap or
            // MemAvailable drops below 4 GiB headroom — never triggered on <= 512K INT4 jobs on 32 GB hosts!).
            const uint64_t mem_avail =
                (host_kv_page_cap_ == UINT32_MAX && nvme_spill_enabled_ && free_host_kv_pool_.empty())
                    ? query_host_mem_available()
                    : 0ull;
            const bool want_nvme_spill = should_spill_kv_page_to_nvme(
                host_kv_pages_, host_kv_page_cap_, mem_avail, page_bytes,
                nvme_spill_enabled_, kNvmeKvSpillMinFreeRamBytes);

            void* host_p = nullptr;
            uint8_t* host_dev_p = nullptr;
            bool spilled_direct_to_nvme = false;

            if (want_nvme_spill) {
                // Defense-in-depth: NEVER spill any page >= write_start_page (max(pos_, 0) / 1024) to NVMe during
                // live prefill/decode, because upcoming qsa_prep_qkv_rope_* kernels will write directly into
                // d_kv_page_ptrs_[write_start_page .. needed_pages - 1]!
                // Only checkpoint restore (allow_spill_unwritten=true) may pre-assign NVMe slots to unwritten pages.
                const uint32_t write_start_page =
                    static_cast<uint32_t>(std::max<int32_t>(pos_, 0)) / KV::kPageTokens;
                const uint32_t spill_limit =
                    allow_spill_unwritten ? allocated_kv_pages_ : std::min<uint32_t>(allocated_kv_pages_, write_start_page);

                // Find the oldest immutable host-resident page (< spill_limit) to spill to NVMe and reuse its pinned host buffer!
                int32_t host_victim = -1;
                auto find_host_victim = [&](uint32_t lo, uint32_t hi) -> int32_t {
                    for (uint32_t i = lo; i < hi; ++i) {
                        if (!kv_pages_[i].in_vram && kv_pages_[i].host_ptr != nullptr && kv_pages_[i].nvme_slot < 0) {
                            return static_cast<int32_t>(i);
                        }
                    }
                    return -1;
                };
                if (spill_limit > start_idx) {
                    host_victim = find_host_victim(start_idx, spill_limit);
                }
                if (host_victim < 0 && spill_limit > 0u) {
                    host_victim = find_host_victim(0u, std::min<uint32_t>(start_idx, spill_limit));
                }

                if (host_victim >= 0) {
                    if (!cuda_stream_sync(stream_, err)) return false;
                    if (!open_nvme_spill_file(err)) return false;
                    if ((nvme_next_slot_ & 15u) == 0u && !check_nvme_disk_headroom()) return false;
                    auto& vm = kv_pages_[static_cast<size_t>(host_victim)];
                    // Guarantee qsa_indexer NEVER touches kv.pages[host_victim] after NVMe spill!
                    if (vm.idx_vram_ptr == nullptr && vm.idx_host_ptr == nullptr) {
                        void* idx_hp = nullptr;
                        void* idx_dp = nullptr;
                        if (!alloc_pinned_mapped_dyn(idx_hp, idx_dp, idx_page_bytes, err)) return false;
                        const auto* h_src = static_cast<const uint8_t*>(vm.host_ptr);
                        auto* idx_dst = static_cast<uint8_t*>(idx_hp);
                        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                            std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                                        h_src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                                        static_cast<size_t>(idx_layer_stride));
                        }
                        vm.idx_host_ptr = idx_hp;
                        h_idx_page_ptrs_[host_victim] = static_cast<uint8_t*>(idx_dp);
                    }
                    const uint32_t slot = nvme_next_slot_;
                    if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes, vm.host_ptr, page_bytes, err)) {
                        return false;
                    }
                    ++nvme_next_slot_;
                    host_p = vm.host_ptr;
                    host_dev_p = vm.dev_ptr;
                    vm.host_ptr = nullptr;
                    vm.dev_ptr = nullptr;
                    vm.nvme_slot = static_cast<int32_t>(slot);
                    h_kv_page_ptrs_[host_victim] = nullptr;
                    if (host_kv_pages_ > 0u) --host_kv_pages_;
                    ++nvme_spilled_pages_;
                    nvme_page_mask_[static_cast<uint32_t>(host_victim) >> 6] |=
                        (1ull << (static_cast<uint32_t>(host_victim) & 63u));
                    ++stats_.nvme_kv_page_spills;
                } else if (cold >= 0 && static_cast<uint32_t>(cold) < spill_limit) {
                    // Direct VRAM -> NVMe spill (e.g. EXTENSA_KV_HOST_CAP_PAGES=0): keep 0 resident host pages!
                    if (!cuda_stream_sync(stream_, err)) return false;
                    if (!open_nvme_spill_file(err)) return false;
                    if ((nvme_next_slot_ & 15u) == 0u && !check_nvme_disk_headroom()) return false;
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    void* idx_hp = nullptr;
                    uint8_t* idx_dev_p = idx_vp;
                    auto rollback_idx_vp = [&]() {
                        if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
                        if (idx_hp != nullptr) cuda_free_pinned_small(idx_hp);
                    };
                    if (idx_vp != nullptr) {
                        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                            const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                     static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                            uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                            if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                rollback_idx_vp();
                                return false;
                            }
                        }
                    } else {
                        void* idx_dp = nullptr;
                        if (!alloc_pinned_mapped_dyn(idx_hp, idx_dp, idx_page_bytes, err)) return false;
                        idx_dev_p = static_cast<uint8_t*>(idx_dp);
                        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                            const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                     static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                            uint8_t* dst_idx = static_cast<uint8_t*>(idx_hp) + static_cast<size_t>(ql) * idx_layer_stride;
                            if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                rollback_idx_vp();
                                return false;
                            }
                        }
                    }
                    if (h_nvme_spill_bounce_.size() < page_bytes) h_nvme_spill_bounce_.resize(static_cast<size_t>(page_bytes));
                    if (!cuda_copy_d2h_async(h_nvme_spill_bounce_.data(), kv_pages_[cold].dev_ptr, page_bytes, stream_, err) ||
                        !cuda_stream_sync(stream_, err)) {
                        rollback_idx_vp();
                        return false;
                    }
                    const uint32_t slot = nvme_next_slot_;
                    if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes,
                                                h_nvme_spill_bounce_.data(), page_bytes, err)) {
                        rollback_idx_vp();
                        return false;
                    }
                    ++nvme_next_slot_;
                    uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                    const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                    kv_pages_[cold] = KvPageMeta{false, 0u, nullptr, nullptr, idx_vp, idx_hp, static_cast<int32_t>(slot)};
                    h_kv_page_ptrs_[cold] = nullptr;
                    h_idx_page_ptrs_[cold] = idx_dev_p;
                    ++nvme_spilled_pages_;
                    nvme_page_mask_[static_cast<uint32_t>(cold) >> 6] |=
                        (1ull << (static_cast<uint32_t>(cold) & 63u));
                    ++stats_.nvme_kv_page_spills;
                    kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
                    h_kv_page_ptrs_[p] = reused_vram;
                    h_idx_page_ptrs_[p] = nullptr;
                    spilled_direct_to_nvme = true;
                }
            }

            if (!spilled_direct_to_nvme) {
                if (host_p == nullptr) {
                    if (!free_host_kv_pool_.empty()) {
                        host_p = free_host_kv_pool_.back().first;
                        host_dev_p = free_host_kv_pool_.back().second;
                        free_host_kv_pool_.pop_back();
                    } else {
                        void* dp = nullptr;
                        if (!alloc_pinned_mapped_dyn(host_p, dp, page_bytes, err)) return false;
                        host_dev_p = static_cast<uint8_t*>(dp);
                    }
                }

                if (cold >= 0) {
                    if (!cuda_stream_sync(stream_, err)) {
                        free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                        return false;
                    }
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    if (idx_vp != nullptr) {
                        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                            const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                     static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                            uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                            if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                free_idx_vram_pool_.push_back(idx_vp);
                                free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                                return false;
                            }
                        }
                    }
                    if (!cuda_copy_d2h_async(host_p, kv_pages_[cold].dev_ptr, page_bytes, stream_, err) ||
                        !cuda_stream_sync(stream_, err)) {
                        if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
                        free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                        return false;
                    }
                    uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                    const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                    kv_pages_[cold] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
                    ++host_kv_pages_;
                    h_kv_page_ptrs_[cold] = host_dev_p;
                    h_idx_page_ptrs_[cold] = idx_vp;
                    kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
                    h_kv_page_ptrs_[p] = reused_vram;
                    h_idx_page_ptrs_[p] = nullptr;
                } else {
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    kv_pages_[p] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
                    ++host_kv_pages_;
                    h_kv_page_ptrs_[p] = host_dev_p;
                    h_idx_page_ptrs_[p] = idx_vp;
                }
            }
        }
        ++allocated_kv_pages_;
        ptrs_dirty = true;
    }

    ptrs_dirty = false;
    if (!cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    if (!cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::release_kv_pages(std::string& err, bool reclaim_host_pool) {
    const bool has_work = (allocated_kv_pages_ > 0u) || (nvme_spilled_pages_ > 0u) ||
                          (d_idx_scores_ != d_idx_scores_static_) ||
                          (reclaim_host_pool && (!free_host_kv_pool_.empty() || !nvme_stage_chunks_.empty()));
    if (!has_work) return true;
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;
    for (uint32_t i = 0; i < allocated_kv_pages_; ++i) {
        if (kv_pages_[i].host_ptr) {
            if (reclaim_host_pool) {
                cuda_free_pinned_small(kv_pages_[i].host_ptr);
            } else {
                free_host_kv_pool_.emplace_back(kv_pages_[i].host_ptr, kv_pages_[i].dev_ptr);
            }
        }
        if (kv_pages_[i].idx_host_ptr) {
            cuda_free_pinned_small(kv_pages_[i].idx_host_ptr);
        }
        kv_pages_[i] = KvPageMeta{};
        h_kv_page_ptrs_[i] = nullptr;
        h_idx_page_ptrs_[i] = nullptr;
    }
    free_idx_vram_pool_.clear();
    nvme_page_mask_.fill(0ull);
    nvme_spilled_pages_ = 0;
    nvme_next_slot_ = 0;
    host_kv_pages_ = 0;
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    close_nvme_spill_file();
    if (reclaim_host_pool) {
        trim_host_kv_pool(0u);
        repin_expert_slabs("kv release");
        release_nvme_stage_chunks();
        h_nvme_cells_buf_.clear();
        h_nvme_cells_buf_.shrink_to_fit();
        h_nvme_spill_bounce_.clear();
        h_nvme_spill_bounce_.shrink_to_fit();
    } else {
        for (auto& sl : nvme_stage_slots_) {
            sl.page_id = -1;
            sl.qsa_layer = -1;
            sl.last_used = 0;
            sl.pinned_gen = 0;
        }
        std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    }
    d_idx_scores_ = d_idx_scores_static_;
    d_idx_scores_cap_blocks_ = d_idx_scores_static_cap_blocks_;
    d_idx_scores_borrowed_slots_ = 0u;
    idx_scores_dyn_vram_.release();
    if (w_ != nullptr) {
        active_expert_slots_ = w_->expert_cache_slots;
    }
    device_expert_map_dirty_ = true;
    heap_rebuild();
    return true;
}

int32_t Qwen4Engine::sam_find_edge(int32_t state, int32_t tok) const {
    const auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok) return st.v0;
    if (st.k1 == tok) return st.v1;
    if (st.overflow >= 0) {
        for (const auto& kv : sam_overflow_[static_cast<size_t>(st.overflow)]) {
            if (kv.first == tok) return kv.second;
        }
    }
    return -1;
}

void Qwen4Engine::sam_set_edge(int32_t state, int32_t tok, int32_t dst) {
    auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok || st.k0 < 0) {
        st.k0 = tok;
        st.v0 = dst;
        return;
    }
    if (st.k1 == tok || st.k1 < 0) {
        st.k1 = tok;
        st.v1 = dst;
        return;
    }
    if (st.overflow < 0) {
        st.overflow = static_cast<int32_t>(sam_overflow_.size());
        sam_overflow_.emplace_back();
    }
    auto& ov = sam_overflow_[static_cast<size_t>(st.overflow)];
    for (auto& kv : ov) {
        if (kv.first == tok) {
            kv.second = dst;
            return;
        }
    }
    ov.emplace_back(tok, dst);
}

void Qwen4Engine::sam_extend(int32_t tok, int32_t pos) {
    const int32_t cur = static_cast<int32_t>(sam_nodes_.size());
    sam_nodes_.emplace_back();
    sam_nodes_[static_cast<size_t>(cur)].len = sam_nodes_[static_cast<size_t>(sam_last_)].len + 1;
    sam_nodes_[static_cast<size_t>(cur)].last_pos = pos;

    int32_t p = sam_last_;
    while (p >= 0 && sam_find_edge(p, tok) < 0) {
        sam_set_edge(p, tok, cur);
        p = sam_nodes_[static_cast<size_t>(p)].link;
    }
    if (p < 0) {
        sam_nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = sam_find_edge(p, tok);
        if (sam_nodes_[static_cast<size_t>(p)].len + 1 == sam_nodes_[static_cast<size_t>(q)].len) {
            sam_nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(sam_nodes_.size());
            SamState cl = sam_nodes_[static_cast<size_t>(q)];
            cl.len = sam_nodes_[static_cast<size_t>(p)].len + 1;
            if (cl.overflow >= 0) {
                const int32_t new_ov = static_cast<int32_t>(sam_overflow_.size());
                sam_overflow_.push_back(sam_overflow_[static_cast<size_t>(cl.overflow)]);
                cl.overflow = new_ov;
            }
            sam_nodes_.push_back(cl);
            while (p >= 0 && sam_find_edge(p, tok) == q) {
                sam_set_edge(p, tok, clone);
                p = sam_nodes_[static_cast<size_t>(p)].link;
            }
            sam_nodes_[static_cast<size_t>(q)].link = clone;
            sam_nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    // Propagate most-recent occurrence `pos` up the top 16 suffix links (O(1) bounded) so recency stays fresh!
    int32_t up = sam_nodes_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 16 && up > 0; ++hop) {
        auto& ust = sam_nodes_[static_cast<size_t>(up)];
        if (ust.last_pos == pos) break;
        ust.last_pos = pos;
        up = ust.link;
    }
    sam_last_ = cur;
}

bool Qwen4Engine::sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            const auto& ns = sam_nodes_[static_cast<size_t>(nxt)];
            out_match_pos = ns.last_pos;
            out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(q)].len + 1);
            return (out_match_pos >= 0 && out_match_len > 0u);
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

void Qwen4Engine::sam_match_lengths(int32_t anchor_tok, const int32_t* toks, uint32_t n, uint32_t& out_ml_anchor,
                                    uint32_t* out_ml) const {
    out_ml_anchor = 0u;
    for (uint32_t j = 0u; j < n; ++j) out_ml[j] = 0u;
    if (sam_nodes_.size() <= 1u) return;
    int32_t q = sam_last_;
    int32_t len = sam_nodes_[static_cast<size_t>(q)].len;
    auto step = [&](int32_t tok) {
        while (q > 0 && sam_find_edge(q, tok) < 0) {
            q = sam_nodes_[static_cast<size_t>(q)].link;
            len = (q >= 0) ? sam_nodes_[static_cast<size_t>(q)].len : 0;
        }
        if (q < 0) {
            q = 0;
            len = 0;
        }
        const int32_t nxt = sam_find_edge(q, tok);
        if (nxt >= 0) {
            q = nxt;
            ++len;
        } else {
            len = 0;
        }
        return static_cast<uint32_t>(len);
    };
    out_ml_anchor = step(anchor_tok);
    for (uint32_t j = 0u; j < n; ++j) out_ml[j] = step(toks[j]);
}

bool Qwen4Engine::sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok,
                                         int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            int32_t u = nxt;
            while (u >= 0) {
                const int32_t nxt2 = sam_find_edge(u, next_tok);
                if (nxt2 >= 0) {
                    const auto& ns = sam_nodes_[static_cast<size_t>(nxt2)];
                    out_match_pos = ns.last_pos;
                    out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(u)].len + 1);
                    return (out_match_pos >= 0 && out_match_len >= 2u);
                }
                u = sam_nodes_[static_cast<size_t>(u)].link;
            }
            return false;
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

void Qwen4Engine::ngram_clear() {
    sam_nodes_.clear();
    sam_overflow_.clear();
    sam_nodes_.emplace_back();  // root state 0: link=-1, len=0
    sam_last_ = 0;
}

void Qwen4Engine::ngram_index_range(size_t begin_idx, size_t end_idx) {
    if (sam_nodes_.empty()) ngram_clear();
    const size_t n = std::min(end_idx, history_tokens_.size());
    for (size_t i = begin_idx; i < n; ++i) {
        sam_extend(history_tokens_[i], static_cast<int32_t>(i));
    }
}

void Qwen4Engine::ngram_rebuild() {
    ngram_clear();
    sam_nodes_.reserve(history_tokens_.size() * 2u + 16u);
    ngram_index_range(0u, history_tokens_.size());
}

bool Qwen4Engine::reset(std::string& err) {
    shadow_presync_join();
    if (!sync_commit_stream(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    pos_ = 0;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    history_image_spans_.clear();
    prev_tok1_ = -1;
    prev_tok2_ = -1;
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    for (auto& e : stoch_beta_ema_) e.fill(0.0f);
    if (stoch_calib_enabled()) {
        stoch_beta_low_ = 0.75f;
        stoch_beta_high_ = 0.85f;
        stoch_beta_low_p1_ = 0.75f;
        stoch_beta_high_p1_ = 0.85f;
    } else {
        stoch_beta_low_ = 0.45f;
        stoch_beta_high_ = 0.45f;
        stoch_beta_low_p1_ = 0.45f;
        stoch_beta_high_p1_ = 0.45f;
    }
    history_tokens_.clear();
    ngram_clear();
    // Phase 13A: Reclaim oversized SAM / history vectors after long 256K-1M runs (without churning small chats).
    if (history_tokens_.capacity() > 32768u) {
        std::vector<int32_t>().swap(history_tokens_);
    }
    if (sam_nodes_.capacity() > 65536u) {
        sam_nodes_.shrink_to_fit();
    }
    if (sam_overflow_.capacity() > 16384u) {
        std::vector<std::vector<std::pair<int32_t, int32_t>>>().swap(sam_overflow_);
    }
    if (!release_kv_pages(err, /*reclaim_host_pool=*/true)) return false;
    if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->reset(stream_, err)) return false;
    }
    return cuda_stream_sync(stream_, err);
}


bool Qwen4Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::copy_logits_rows_to_host(std::vector<float>& out_logits, uint32_t rows, std::string& err) {
    if (rows == 0u || rows > kMaxLogitsRows || (rows > 1u && drafter_ == nullptr)) {
        err = "copy_logits_rows_to_host: bad row count";
        return false;
    }
    out_logits.resize(static_cast<size_t>(rows) * Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::sample_next(const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens,
                              int32_t& out_token,
                              std::string& err,
                              const server::JsonGrammarRunner* grammar,
                              server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    if (grammar_active && grammar->is_complete()) {
        out_token = S::kEosTokenId;
        return true;
    }
    if (tc_active) {
        const auto forced = tool_choice->forced_draft_tokens(1u);
        if (!forced.empty()) {
            out_token = forced[0];
            ++stats_.grammar_forced_tokens;
            tool_choice->add_forced_tokens_emitted(1u);
            return true;
        }
    }
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        std::vector<int32_t> pen_ids;
        std::vector<uint32_t> pen_counts;
        pen_ids.reserve(sorted_rec.size());
        pen_counts.reserve(sorted_rec.size());
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            pen_ids.push_back(tok);
            pen_counts.push_back(cnt);
            i += cnt;
        }
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                // Phase 13A: Use d_b_tmp8192_ (262,144 floats = 1 MiB, free before topk/argmax!) for up to 65,536 unique tokens.
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp8192_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp8192_ + kMaxGpuPenUnique);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, 1u, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        nullptr, 0u, params.repetition_penalty, stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    if (grammar_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (grammar->is_token_allowed(grammar->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = grammar->select_best_allowed_full_vocab(h_logits_.data(), S::kVocabSize);
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (tc_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (tool_choice->is_token_allowed(tool_choice->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), h_logits_.data(), S::kVocabSize);
            if (out_token < 0) out_token = S::kEosTokenId;
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!kernels::argmax_batch_f32(d_logits_, 1u, S::kVocabSize, d_b_tmp8192_, d_argmax_id_, stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    const uint32_t k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                           ? static_cast<uint32_t>(params.top_k)
                           : 64u;
    std::vector<std::pair<float, int32_t>> top;
    if (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && k <= 64u) {
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + k;
        if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, k, d_b_tmp8192_, d_tk_ids, d_tk_vals, stream_, err))
            return false;
        std::vector<int32_t> h_ids(k);
        std::vector<float> h_vals(k);
        if (!cuda_copy_d2h_async(h_ids.data(), d_tk_ids, k * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_vals.data(), d_tk_vals, k * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        top.resize(k);
        for (uint32_t i = 0; i < k; ++i) top[i] = {h_vals[i], h_ids[i]};
    } else {
        if (!copy_logits_to_host(h_logits_, err)) return false;

        if (has_rep_pen && !gpu_rep_pen_applied) {
            const float rp = params.repetition_penalty;
            for (int32_t t : recent_tokens) {
                if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                    float& v = h_logits_[t];
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
            }
        }

        if (params.temperature <= 0.0f) {
            out_token = static_cast<int32_t>(
                std::max_element(h_logits_.begin(), h_logits_.end()) - h_logits_.begin());
            return true;
        }

        top.reserve(S::kVocabSize);
        for (uint32_t i = 0; i < S::kVocabSize; ++i) top.emplace_back(h_logits_[i], static_cast<int32_t>(i));
        std::nth_element(top.begin(), top.begin() + k, top.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        top.resize(k);
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-p nucleus cutoff
    uint32_t cut = k;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < cut; ++i) norm_sum += probs[i];
    float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
    for (uint32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) {
            out_token = top[i].second;
            return true;
        }
    }
    out_token = top[cut - 1].second;
    return true;
}


}  // namespace extensa::models::qwen4_moe
