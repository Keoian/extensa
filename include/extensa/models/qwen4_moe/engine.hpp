#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/moe_skip.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/suffix_cache.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace extensa::server {
class JsonGrammarRunner;
class ToolChoiceRunner;
}

namespace extensa::models::qwen4_moe {

using ::extensa::CancelCheck;
using ::extensa::SamplingParams;

struct LayerJoinStats {
    uint64_t calls{0};
    uint64_t hit_pairs{0};
    uint64_t miss_pairs{0};
    uint64_t unique_hits{0};
    uint64_t unique_misses{0};
    uint64_t cpu_bound_calls{0};
    double gpu_arm_ms{0.0};        // GPU shared + hit experts elapsed from ev_router_
    double cpu_arm_ms{0.0};        // Host classify + CPU misses wall from ev_router_ sync
    double cpu_compute_ms{0.0};    // Pure run_grouped_misses wall
    double join_max_ms{0.0};       // sum of max(G, C)
    double join_gpu_ms{0.0};       // GPU elapsed from ev_router_ to pre-H2D event
    double cpu_bubble_ms{0.0};     // GPU-idle bubble waiting for CPU (ev_gpu_done_ -> ev_pre_h2d_)
    double gpu_excess_ms{0.0};     // sum of max(0, G - C)
    double return_combine_ms{0.0}; // GPU elapsed from ev_pre_h2d_ to ev_combine_done_
};

struct EngineStats {
    uint64_t tokens_processed{0};
    uint64_t expert_cache_hits{0};
    uint64_t expert_cache_misses{0};
    uint64_t decode_expert_hits{0};
    uint64_t decode_expert_misses{0};
    uint64_t decode_pcie_split_experts{0};
    uint64_t decode_pcie_inplace_promos{0};
    // EXTENSA_MOE_SKIP (opt-in): unique CPU experts run in decode/verify, experts and (token, expert) pairs skipped,
    // substitute pairs run from VRAM instead.
    uint64_t decode_cpu_experts{0};
    uint64_t skip_dropped_experts{0};
    uint64_t skip_dropped_pairs{0};
    uint64_t skip_subst_pairs{0};
    uint64_t round_promos_launched{0};
    uint64_t expert_evictions{0};    // VRAM cache slots taken from a resident expert (round + in-place promotions)
    uint64_t tail_promos{0};         // promotions read from the pageable (unpinned) arena tail via a bounce buffer
    uint64_t ple_ram_hits{0};
    uint64_t ple_ssd_reads{0};
    uint64_t nvme_kv_page_spills{0};
    uint64_t nvme_kv_page_reads{0};
    double ple_io_ms{0.0};
    double miss_h2d_ms{0.0};
    // Optional fine-grained GPU profile breakdown (populated when set_profile(true))
    double prof_ple_gpu_ms{0.0};
    double prof_hc_ms{0.0};
    double prof_gdn_ms{0.0};
    double prof_qsa_ms{0.0};
    double prof_router_shared_ms{0.0};
    double prof_miss_dma_ms{0.0};
    double prof_moe_gpu_ms{0.0};
    double prof_lm_head_ms{0.0};
    // DFlash2 speculative decoding counters
    uint64_t spec_rounds{0};
    uint64_t spec_drafted{0};
    uint64_t spec_accepted{0};
    uint64_t spec_branch_b_wins{0};
    uint64_t grammar_forced_tokens{0};
    double prof_dflash_draft_ms{0.0};
    double prof_dflash_verify_ms{0.0};
    double prof_dflash_rollback_ms{0.0};
    double prof_dflash_commit_ms{0.0};
    // Per-layer GPU/CPU join timeline & CPU sub-stage profile (zero overhead when profile_ == false)
    std::array<LayerJoinStats, Qwen4A3BShape::kNumLayers> layer_join{};
    ops::CpuStageProfile cpu_prof{};
};

// Compute the 16 global PLE table row IDs for token `tok` with predecessors `prev1` (t-1) and `prev2` (t-2).
// Exported for unit testing against exact Qwen4 PLE n-gram hash semantics.
void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]);

struct PleCacheLayout {
    static constexpr uint32_t kDefaultMb = 8u;
    static constexpr uint32_t kHighRamDefaultMb = 64u;
    static constexpr uint64_t kHighRamThresholdBytes = 24ull << 30;  // 24 GiB
    static constexpr uint32_t kMinMb = 1u;
    static constexpr uint32_t kMaxMb = 256u;

    uint32_t cache_mb{kDefaultMb};
    uint32_t entries{65536u};
    uint32_t mask{65535u};
    uint32_t hash_shift{48u};

    uint32_t index(uint64_t gid) const {
        return static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> hash_shift) & mask;
    }
};

// Compute power-of-2 PLE row cache layout from requested MiB (clamped to [1, 256], rounded down to power of 2).
PleCacheLayout compute_ple_cache_layout(uint32_t requested_mb);

// Confidence-gated dynamic verify window V in [min(min_V, max_V) .. max_V]:
// Trims doomed tail draft tokens once cumulative draft confidence drops below `conf_thresh`
// (conf_thresh <= 0 disables trimming and returns max_V).
uint32_t compute_dynamic_verify_window(const float* draft_probs,
                                       uint32_t max_V,
                                       float conf_thresh,
                                       uint32_t min_V = 3u);

// Baseline inclusive stochastic verify window for T > 0 Block Verification:
// Includes the crossing token at (cum < 0.015 || pr < 0.14) with min_V = (p0 >= 0.35 ? 4 : 3)
// so high-acceptance stochastic chains are never over-trimmed.
uint32_t compute_stochastic_verify_window(const float* draft_probs, uint32_t max_V);

// Miss-spike-aware round-boundary expert promotion burst budget:
// Steady-state `base_burst` (default 18) fits inside the lm_head + DFlash2 draft overlap window;
// bursts 3x-4x up to `max_burst` (default 72) ONLY during transient cold-start or sudden miss spikes.
uint32_t compute_promo_burst_limit(float round_miss_rate,
                                   float miss_ema,
                                   uint32_t rounds_since_prefill,
                                   uint32_t base_burst = 18u,
                                   uint32_t max_burst = 72u);

// Phase 9C reuse-gated admission helper:
// Prevents transient burst misses from evicting hot resident VRAM slots unless the candidate
// demonstrates multi-token demand or recent repeat demand AND clears the hysteresis margin.
inline bool should_admit_expert_swap(float cand_score,
                                     float victim_score,
                                     uint32_t miss_cnt,
                                     uint32_t steps_since_last_miss,
                                     bool severe_spike,
                                     float steady_hyst = 1.15f,
                                     float spike_hyst = 1.06f,
                                     uint32_t max_recency_steps = 32u) {
    if (victim_score < 0.0f) return true;
    const bool proven_reuse =
        (miss_cnt >= 2u) || (steps_since_last_miss > 0u && steps_since_last_miss <= max_recency_steps);
    if (!proven_reuse) return false;
    const float hyst = severe_spike ? spike_hyst : steady_hyst;
    return cand_score >= victim_score * hyst;
}

// B7: Sublinear LRFU multiplicity weight (prevents an 8-token verify burst from over-weighting 8x vs cross-round reuse).
inline float lrfu_sublinear_weight(uint32_t cnt) {
    if (cnt == 0u) return 0.0f;
    return 1.0f + 0.15f * static_cast<float>(cnt - 1u);
}

// B7: Tightened cross-round reuse filter (single-round bypass only for cnt >= 3; cross-round repeat within 32 steps).
inline bool should_admit_expert_swap_v2(float cand_score,
                                        float victim_score,
                                        uint32_t miss_cnt,
                                        uint32_t steps_since_last_miss,
                                        bool severe_spike,
                                        float steady_hyst = 1.15f,
                                        float spike_hyst = 1.06f,
                                        uint32_t max_recency_steps = 32u) {
    if (victim_score < 0.0f) return true;
    const bool proven_reuse =
        (miss_cnt >= 3u) || (steps_since_last_miss > 0u && steps_since_last_miss <= max_recency_steps);
    if (!proven_reuse) return false;
    const float hyst = severe_spike ? spike_hyst : steady_hyst;
    return cand_score >= victim_score * hyst;
}

// B7: Anti-thrashing victim lock — never evict a VRAM slot hit in the last `lock_rounds` (default 4) rounds.
inline bool is_victim_slot_locked(uint32_t slot_last_hit_round,
                                  uint32_t current_round,
                                  uint32_t lock_rounds = 4u) {
    return slot_last_hit_round > 0u && current_round >= slot_last_hit_round &&
           (current_round - slot_last_hit_round) <= lock_rounds;
}

// B7: Calibrate steady-state idle-DDR5 promotion burst from PCIe link gen & width.
inline uint32_t calibrate_pcie_base_burst(int pcie_gen, int pcie_width) {
    if (pcie_gen <= 0 || pcie_width <= 0) return 18u;
    const int gen_mult = (pcie_gen >= 5) ? 4 : ((pcie_gen == 4) ? 2 : 1);
    const int score = gen_mult * pcie_width;
    if (score >= 32) return 24u;  // Gen5 x8 / Gen4 x16+
    if (score >= 16) return 18u;  // Gen4 x8 / Gen3 x16
    return 12u;                   // Gen3 x8 / Gen4 x4 or slower
}

// B7: Smooth exposed-criticality multiplier (1.0 -> 1.8x) scaled by measured CPU bubble above GPU arm.
inline double compute_exp_mult_v2(double cpu_compute_ms, double est_gpu_ms) {
    if (cpu_compute_ms <= est_gpu_ms) return 1.0;
    const double bubble_ms = cpu_compute_ms - est_gpu_ms;
    const double bonus = bubble_ms * 2.0;
    return 1.0 + (bonus > 0.80 ? 0.80 : bonus);
}

// B7: Online per-device EMA update of (gpu_base_ms, gpu_per_hit_ms) replacing hardcoded RTX 5060 constants.
inline void update_gpu_arm_ema(double& base_ms, double& per_hit_ms, uint32_t n_hits, double measured_gpu_ms) {
    if (!(measured_gpu_ms > 0.002 && measured_gpu_ms < 25.0)) return;
    const double pred = base_ms + per_hit_ms * static_cast<double>(n_hits);
    const double err = measured_gpu_ms - pred;
    if (n_hits == 0u) {
        base_ms += 0.08 * err;
    } else {
        base_ms += 0.02 * err;
        per_hit_ms += 0.05 * (err / static_cast<double>(n_hits));
    }
    if (base_ms < 0.005) base_ms = 0.005;
    if (base_ms > 1.0) base_ms = 1.0;
    if (per_hit_ms < 0.001) per_hit_ms = 0.001;
    if (per_hit_ms > 0.25) per_hit_ms = 0.25;
}

// Phase 4 selective multi-token PCIe miss-splitting gate for decode verification:
// Streams a missed expert once over copy_stream_ to Blackwell when routed by >= min_cnt tokens
// on pinned host memory and a promote-in-place victim slot or staging slot is available.
inline bool should_pcie_split_decode_miss(uint32_t miss_cnt,
                                          uint32_t min_cnt,
                                          bool range_pinned,
                                          bool has_target_slot) {
    return (min_cnt > 0u) && (miss_cnt >= min_cnt) && range_pinned && has_target_slot;
}

// Choose smart default PLE cache size (64 MiB when host RAM >= 24 GiB, else 8 MiB).
uint32_t default_ple_cache_mb_for_host_ram(uint64_t total_host_ram_bytes);

// Phase 13A: Decide whether allocating another pinned host KV page should spill the oldest
// cold host KV page to NVMe to preserve OS RAM headroom (>= 4 GiB by default).
// Never triggers below 512K on 32 GB hosts unless EXTENSA_KV_HOST_CAP_PAGES forces a tighter cap.
inline bool should_spill_kv_page_to_nvme(uint32_t current_host_pages,
                                         uint32_t explicit_host_cap,
                                         uint64_t mem_avail_bytes,
                                         uint64_t page_bytes,
                                         bool nvme_spill_enabled = true,
                                         uint64_t min_free_ram_bytes = (2560ull << 20)) {
    if (!nvme_spill_enabled) return false;
    if (explicit_host_cap != UINT32_MAX) {
        return current_host_pages >= explicit_host_cap;
    }
    if (mem_avail_bytes == 0ull) return false;
    return mem_avail_bytes < (min_free_ram_bytes + page_bytes);
}

struct PrefillMegaBatchPlan {
    static constexpr uint32_t kHardMaxBatch = 16384u;
    static constexpr uint32_t kDenseTile = 256u;
    static constexpr uint32_t kStageHalf = 32u;
    static constexpr uint32_t kMaxStageBufs = 6u;
    static constexpr uint32_t kMaxWavePairs = 16384u;

    uint32_t mega_batch{0u};       // Chosen batch size <= requested_batch (0 if VRAM pool too small)
    uint32_t dense_tile{kDenseTile};
    uint32_t n_stage_bufs{2u};
    uint32_t n_borrow_slots{0u};
    uint64_t borrow_bytes{0u};
};

// Dynamically size a prefill mega-batch (up to 16384 tokens) to available borrowable VRAM slots
// while preserving resident expert cache headroom and keeping dense sub-tiles compact (T=256).
PrefillMegaBatchPlan compute_prefill_megabatch_plan(uint32_t requested_batch,
                                                    uint32_t active_expert_slots,
                                                    uint32_t cur_pos,
                                                    uint32_t indexer_budget,
                                                    uint32_t drafter_window,
                                                    uint32_t drafter_num_taps,
                                                    bool hybrid_cpu_enabled = false,
                                                    uint32_t max_batch_cap = PrefillMegaBatchPlan::kHardMaxBatch,
                                                    bool pf_f32 = false,
                                                    uint64_t expert_slot_bytes = Qwen4A3BShape::kExpertSlotBytes);

struct PrefillMoeSplit {
    uint32_t cpu_experts{0u};
    uint32_t gpu_experts{0u};
    uint32_t cpu_pairs{0u};
    uint32_t gpu_pairs{0u};
};

// Split active missed experts (sorted ascending by token count) between CPU pool and GPU streaming.
// env_cpu_share < 0 enables balanced auto-tuning (calibrated to pinned vs pageable PCIe and FP4 TC speed);
// env_cpu_share == 0 disables CPU offload; (0, 1] enforces an explicit fraction of missed experts on CPU.
// s57_cpu_pace (Stage 57 closed-loop pacing multiplier, default 1.0) scales the CPU budget dynamically
// using observed t_cpu_ms / t_gpu_ms from previous layers so CPU misses finish in lockstep with GPU waves.
PrefillMoeSplit plan_prefill_moe_split(const uint32_t* sorted_miss_cnts,
                                       uint32_t n_miss,
                                       uint32_t batch,
                                       uint32_t resident_pairs,
                                       float env_cpu_share,
                                       bool fp4_tc_active = false,
                                       bool experts_pinned = true,
                                       float s57_cpu_pace = 1.0f);

// Wave 2 runtime toggles (all default to ON / 1 for paired A/B/B/A gating).
bool prefix_logit_cache_enabled();
bool prefix_no_oversplit_enabled();
bool prefill_s57_pace_enabled();

// Compact intermediate checkpoint boundaries to prevent cold multi-turn over-splitting:
// When no_oversplit is true, keeps at most ONE high-value intermediate boundary (preferring the
// pre-last-message / deepest valid boundary, or sys_prefix_hint) so a cold multi-turn prefill
// executes in <= 2 contiguous forward_batch() calls instead of streaming 13 GB of experts per turn!
std::vector<uint32_t> compact_prefill_ckpt_bounds(uint32_t start_off,
                                                  uint32_t prompt_len,
                                                  uint32_t sys_prefix_hint,
                                                  const std::vector<uint32_t>& sorted_unique_bounds,
                                                  bool no_oversplit = true);

// Stage 57 Prefill CPU-Share Closed-Loop Pacing Controller:
// Dynamically adjusts the CPU vs GPU expert split multiplier from previous layers' measured
// (t_cpu_ms, t_gpu_ms) so CPU misses complete ~8% ahead of GPU waves (zero tail stall!).
struct PrefillS57Pacer {
    static constexpr float kTargetRatio = 0.92f;
    static constexpr float kMinScale = 0.20f;
    static constexpr float kMaxScale = 2.50f;

    float pace_scale{1.0f};
    double ema_cpu_ms{0.0};
    double ema_gpu_ms{0.0};
    uint32_t samples{0u};

    void reset() {
        pace_scale = 1.0f;
        ema_cpu_ms = 0.0;
        ema_gpu_ms = 0.0;
        samples = 0u;
    }

    float observe(double cpu_ms, double gpu_ms) {
        if (!(cpu_ms > 0.005 && gpu_ms > 0.05)) return pace_scale;
        if (samples == 0u) {
            ema_cpu_ms = cpu_ms;
            ema_gpu_ms = gpu_ms;
        } else {
            ema_cpu_ms = 0.65 * ema_cpu_ms + 0.35 * cpu_ms;
            ema_gpu_ms = 0.65 * ema_gpu_ms + 0.35 * gpu_ms;
        }
        ++samples;
        const double ratio = std::clamp(cpu_ms / gpu_ms, 0.15, 4.0);
        const double gain = (ratio > static_cast<double>(kTargetRatio)) ? 0.55 : 0.30;
        const double mult = std::pow(static_cast<double>(kTargetRatio) / ratio, gain);
        pace_scale = std::clamp(static_cast<float>(static_cast<double>(pace_scale) * mult), kMinScale, kMaxScale);
        return pace_scale;
    }
};

// Host-RAM (+ optional NVMe disk sidecar) exact-retry raw FP32 boundary logit cache (0 B VRAM!).
// Stores 248,320 * 4 B = 993,280 B (~992 KB) bit-exact FP32 logits keyed by exact token sequence,
// enabling <5 ms TTFT exact-retry / regeneration / multi-sample prefix cache hits with 0.00e+00 diff.
class PrefixLogitCache {
public:
    static constexpr size_t kDefaultMaxEntries = 64u;

    struct Entry {
        uint64_t token_hash{0u};
        std::vector<int32_t> tokens;
        std::vector<float> logits;
        uint64_t last_used_seq{0u};
    };

    explicit PrefixLogitCache(size_t max_entries = kDefaultMaxEntries) : max_entries_(max_entries) {}

    void clear();
    void store(const std::vector<int32_t>& tokens, const float* logits, size_t vocab_size);
    const std::vector<float>* find_exact(const std::vector<int32_t>& tokens);

    bool save_to_disk(const std::string& dir,
                      uint64_t fingerprint,
                      const std::vector<int32_t>& tokens,
                      const float* logits,
                      size_t vocab_size,
                      std::string& err) const;
    bool load_from_disk(const std::string& dir,
                        uint64_t fingerprint,
                        const std::vector<int32_t>& tokens,
                        size_t expected_vocab,
                        std::vector<float>& out_logits) const;

    size_t size() const { return entries_.size(); }
    uint64_t ram_bytes() const;
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    const std::vector<Entry>& entries() const { return entries_; }

private:
    size_t max_entries_{kDefaultMaxEntries};
    uint64_t lru_seq_{0u};
    uint64_t hits_{0u};
    uint64_t misses_{0u};
    std::vector<Entry> entries_;
};

// Persistent lightweight background worker for early async PLE NVMe io_uring submission
// before Layer 0 (zero per-round thread spawn / heap allocation; RAII join on destruction).
struct AsyncPleWorker {
    using JobFn = bool (*)(void*, std::string&);

    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::thread th;
    JobFn fn{nullptr};
    void* ctx{nullptr};
    uint64_t job_gen{0u};
    uint64_t done_gen{0u};
    bool in_flight{false};
    bool stop{false};
    bool last_ok{true};
    std::string last_err;

    AsyncPleWorker() = default;
    ~AsyncPleWorker() { shutdown(); }
    AsyncPleWorker(const AsyncPleWorker&) = delete;
    AsyncPleWorker& operator=(const AsyncPleWorker&) = delete;

    void submit(JobFn f, void* c) {
        if (!th.joinable()) {
            stop = false;
            th = std::thread([this]() { run_loop(); });
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = f;
            ctx = c;
            last_ok = true;
            last_err.clear();
            in_flight = true;
            ++job_gen;
        }
        cv_start.notify_one();
    }

    bool wait(std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        if (!in_flight) return true;
        cv_done.wait(lk, [&]() { return done_gen == job_gen; });
        in_flight = false;
        const bool ok = last_ok;
        if (!ok && err.empty()) err = last_err;
        return ok;
    }

    // True when the last submitted job has finished (or none is in flight); never blocks on the job.
    bool done() {
        std::lock_guard<std::mutex> lk(mu);
        return !in_flight || done_gen == job_gen;
    }

    void wait_ignore() {
        std::unique_lock<std::mutex> lk(mu);
        if (!in_flight) return;
        cv_done.wait(lk, [&]() { return done_gen == job_gen; });
        in_flight = false;
    }

    void shutdown() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++job_gen;
        }
        cv_start.notify_one();
        th.join();
        in_flight = false;
    }

private:
    void run_loop() {
        uint64_t seen = 0u;
        for (;;) {
            JobFn cur_fn = nullptr;
            void* cur_ctx = nullptr;
            uint64_t cur_gen = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return job_gen != seen; });
                if (stop) break;
                seen = job_gen;
                cur_gen = seen;
                cur_fn = fn;
                cur_ctx = ctx;
            }
            std::string jerr;
            const bool ok = (cur_fn != nullptr) ? cur_fn(cur_ctx, jerr) : true;
            {
                std::lock_guard<std::mutex> lk(mu);
                last_ok = ok;
                last_err = std::move(jerr);
                done_gen = cur_gen;
            }
            cv_done.notify_one();
        }
    }
};

void det_trace_mark(const char* s);  // EXTENSA_DET_TRACE: section marker (engine_decode.cpp)

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Extra VRAM needed in Qwen4Engine when DFlash2 verification + ReplaySSM deferred commit + Phase 4 PCIe staging are enabled
    static constexpr uint64_t kDFlashVerifyReserveBytes = 51ull << 20;
    // Phase 13A: Native 1M elastic KV page table (1,024 x 1,024-token pages), zero small-job static VRAM tax (<= 128K cap),
    // and 65,536-unique GPU repetition penalty capacity (zero extra VRAM bytes).
    static constexpr uint32_t kMaxKvPages = 1024u;
    static constexpr uint32_t kStaticIdxScoresMaxCtx = 131072u;
    static constexpr size_t kMaxGpuPenUnique = 65536u;
    static constexpr uint32_t kNvmeStageChunkSlots = 64u;
    static constexpr uint64_t kNvmeKvSpillMinFreeRamBytes = 2560ull << 20;  // 2.5 GiB OS headroom (matches PinnedArena)
    static constexpr uint64_t kNvmeKvSpillMinFreeDiskBytes = 4ull << 30;
    static constexpr uint32_t kMaxCtxTokens = kMaxKvPages * kernels::QsaKvView::kPageTokens;  // 1,048,576
    // B3: with every expert VRAM-resident and at least this many surplus slots, init() releases the host expert
    // arena, so no expert slot may be borrowed for KV and the hot VRAM KV cap is the surplus alone.
    static constexpr uint32_t kHostArenaReleaseSurplusSlots = 1024u;

    // Hot VRAM KV pages under the expert-pool borrow rule: surplus slots above kTotalExperts hold KV pages outright,
    // and up to 60% of the expert pool may be borrowed (at least 4 pages). 60% rather than the original 10% was
    // measured on a GTX 1070 at ctx 262144: 128K prompt reading +37% and writing +15%, 250K reading +44%, no cost at
    // 1K/16K (pages are only taken when the context needs them).
    struct KvPageBudget {
        uint32_t surplus_pages{0};
        uint32_t borrow_pages{0};
    };
    static constexpr KvPageBudget vram_kv_page_budget(uint32_t expert_cache_slots, uint32_t slots_per_page) {
        using S = Qwen4A3BShape;
        KvPageBudget b{};
        b.surplus_pages = (expert_cache_slots > S::kTotalExperts)
            ? (expert_cache_slots - S::kTotalExperts) / slots_per_page
            : 0u;
        b.borrow_pages = std::max<uint32_t>(
            4u, (std::min<uint32_t>(expert_cache_slots, S::kTotalExperts) * 6u / 10u) / slots_per_page);
        return b;
    }
    // The hot VRAM KV page cap init() ends up with, before it is clamped to max_ctx: the borrow-rule budget, or
    // EXTENSA_VRAM_KV_PAGES when that is set (vram_kv_pages_override >= 0; -1 = unset); then, when B3 releases the host
    // expert arena, at most the surplus pages.
    static constexpr uint32_t effective_vram_kv_pages(uint32_t expert_cache_slots, uint32_t slots_per_page,
                                                      bool host_arena_released, int64_t vram_kv_pages_override) {
        const KvPageBudget b = vram_kv_page_budget(expert_cache_slots, slots_per_page);
        uint32_t pages = b.surplus_pages + b.borrow_pages;
        if (vram_kv_pages_override >= 0) {
            pages = static_cast<uint32_t>(std::min<int64_t>(vram_kv_pages_override, static_cast<int64_t>(UINT32_MAX)));
        }
        if (host_arena_released) pages = std::min(pages, b.surplus_pages);
        return pages;
    }

    // Choices init() makes once the expert slot count is known (--ctx auto, --kv-mode auto).
    struct AutoFitRequest {
        bool ctx{false};  // ignore max_ctx: use the largest whole-page context whose KV fits the hot VRAM KV cap
        bool kv{false};   // ignore q4_kv: INT8, unless max_ctx does not fit the INT8 cap, then INT4 (lossy)
    };
    // What init() derived for an AutoFitRequest; default-constructed when nothing was automatic.
    struct AutoFitResult {
        uint32_t expert_cache_slots{0};
        uint32_t slots_per_page{0};   // of the KV mode the cap was computed for (INT8 = 7, INT4 = 4)
        uint32_t surplus_pages{0};
        uint32_t borrow_pages{0};     // 0 when B3 releases the host arena
        int64_t vram_kv_pages_override{-1};  // EXTENSA_VRAM_KV_PAGES (-1 = unset); replaces surplus + borrow when set
        uint32_t fit_pages{0};        // effective_vram_kv_pages(): largest context in VRAM KV, in 1,024-token pages
        uint32_t ctx_pages{0};        // --ctx auto: the chosen context in pages (fit_pages clamped to 1..kMaxKvPages)
        uint32_t requested_pages{0};  // pages of an explicit max_ctx (KV auto-pick only)
        bool kv_int4_fallback{false}; // KV auto-pick chose INT4 because requested_pages > fit_pages in INT8
    };
    // init() step 2a without the engine state, so it can be unit-tested: the auto choices for a given expert slot
    // count. explicit_q4_kv is the --kv-mode int4 choice (used only when req.kv is false); requested_pages is the
    // explicit --ctx in pages (used only when req.ctx is false).
    static constexpr AutoFitResult compute_auto_fit(AutoFitRequest req, uint32_t expert_cache_slots,
                                                    bool host_arena_released, int64_t vram_kv_pages_override,
                                                    bool explicit_q4_kv, uint32_t requested_pages) {
        AutoFitResult fit{};
        const bool q4 = req.kv ? false : explicit_q4_kv;  // the KV auto-pick sizes as INT8 first
        const uint32_t slots_pp = q4 ? kernels::QsaKvView::kQ4SlotsPerPage : kernels::QsaKvView::kSlotsPerPage;
        const KvPageBudget budget = vram_kv_page_budget(expert_cache_slots, slots_pp);
        fit.expert_cache_slots = expert_cache_slots;
        fit.slots_per_page = slots_pp;
        fit.surplus_pages = budget.surplus_pages;
        fit.borrow_pages = host_arena_released ? 0u : budget.borrow_pages;
        fit.vram_kv_pages_override = (vram_kv_pages_override >= 0) ? vram_kv_pages_override : -1;
        fit.fit_pages =
            effective_vram_kv_pages(expert_cache_slots, slots_pp, host_arena_released, vram_kv_pages_override);
        if (req.ctx) {
            fit.ctx_pages = std::clamp<uint32_t>(fit.fit_pages, 1u, kMaxKvPages);
        } else if (req.kv) {
            fit.requested_pages = requested_pages;
            fit.kv_int4_fallback = requested_pages > fit.fit_pages;
        }
        return fit;
    }

    bool init(Qwen4Weights* weights,
              uint32_t max_ctx,
              std::string& err,
              DFlash2Drafter* drafter = nullptr,
              uint64_t vram_headroom_mib = 64,
              uint32_t ple_cache_mb = 0,
              bool q4_kv = false,
              AutoFitRequest auto_fit = {});
    void release();
    bool has_drafter() const { return drafter_ != nullptr && drafter_->is_loaded(); }

    // Reset all recurrent states (GDN states, conv histories, PLE history, KV cache position, n-gram predecessors).
    bool reset(std::string& err);

    // Run one token through all 40 layers at position `pos` (advances internal state & n-gram history).
    // When `compute_logits` is true, runs final_hc_mixer + lm_head into device logits buffer.
    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    // Batched prefill (chunked via cuBLAS Tensor Cores): reads dense weights ONCE per 32 tokens!
    // Advances internal state for all `count` tokens and optionally computes logits for the last token.
    bool forward_batch(const int32_t* token_ids,
                       uint32_t count,
                       bool compute_last_logits,
                       std::string& err,
                       CancelCheck cancel = {},
                       bool* out_cancelled = nullptr);

    // Smart prefix-cached prefill for multi-turn chat servers:
    // Reuses live engine state on exact continuation or restores system-prompt / turn RAM checkpoints,
    // returning how many prefix tokens were skipped (`out_cached_tokens`).
    // Optional `sys_prefix_hint` marks the end of all leading system turns for system-prompt checkpointing.
    bool prefill_cached(const std::vector<int32_t>& prompt_ids,
                        uint32_t& out_cached_tokens,
                        std::string& err,
                        uint32_t sys_prefix_hint = 0,
                        const std::vector<uint32_t>& extra_ckpt_hints = {},
                        CancelCheck cancel = {},
                        bool* out_cancelled = nullptr);

    // Multimodal vision support (on-demand host RAM weights + borrowed-VRAM GPU ViT, 0 VRAM cost for text-only).
    bool has_vision() const { return vision_.is_available(); }
    const VisionConfig& vision_config() const { return vision_.config(); }

    bool encode_images(const std::vector<PreprocessedImage>& images,
                       VisionEmbeddingBatch& out,
                       std::string& err,
                       bool allow_npu = true);

    bool forward_multimodal_batch(const int32_t* token_ids,
                                  uint32_t count,
                                  const uint16_t* vision_embs_bf16,
                                  uint32_t vision_emb_count,
                                  const std::vector<RopePos3D>& full_pos3d,
                                  int32_t rope_delta_after,
                                  bool compute_last_logits,
                                  std::string& err,
                                  CancelCheck cancel = {},
                                  bool* out_cancelled = nullptr);

    bool prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                   const std::vector<RgbImage>& images,
                                   std::vector<int32_t>& out_expanded_ids,
                                   uint32_t& out_cached_tokens,
                                   std::string& err,
                                   uint32_t sys_prefix_hint = 0,
                                   CancelCheck cancel = {},
                                   bool* out_cancelled = nullptr);

    // Snapshot / restore recurrent state (~63 MiB) to host RAM for instant system-prompt reuse.
    bool save_checkpoint(std::string& err);
    bool restore_checkpoint(std::string& err);

    // skip-eval (evaluation tool only): a cheap fork point at the current position. Saves the recurrent state, the
    // DFlash2 ring, the token history and the expert residency (slot map + LRFU/promotion bookkeeping); KV pages are not
    // copied (positions below pos_ are never rewritten, later ones are rewritten before they are read). fork_restore()
    // rewinds to it and re-uploads the VRAM expert slots whose expert changed. Allocate the KV pages the forks will need
    // (ensure_kv_pages) before fork_save() so no expert slot is borrowed in between.
    bool fork_save(std::string& err);
    bool fork_restore(std::string& err, uint32_t* out_reloaded_slots = nullptr);
    // skip-eval teacher forcing: 2..8 tokens through the verify path (full logits for every row) + full-accept commit.
    bool verify_forward_rows(const int32_t* token_ids, uint32_t batch, std::string& err);
    // skip-eval: no expert promotions while set (residency stays as restored), so arms differ only by the policy.
    void set_freeze_residency(bool on) { freeze_residency_ = on; }
    bool det_hash_dev(const void* d, size_t bytes, uint64_t& h, std::string& err);  // EXTENSA_DET_TRACE helper
    // skip-eval arms chk1 / chk2: EXTENSA_CPU_CHECK mode for one arm (2 = GPU results replace the CPU experts' results).
    void set_cpu_check_mode(uint32_t m) { cpu_check_mode_ = m; }
    // skip-eval arms det0 / det1: EXTENSA_MOE_DET for one arm (on only if the accumulator was allocated at init).
    void set_moe_det(bool on) { moe_det_ = on && d_moe_det_acc_ != nullptr; }
    // skip-eval arms lg0 / lg1: -1 = EXTENSA_LAYER_GRAPH, 0 = off, 1 = on.
    void set_layer_graph_override(int mode) { lg_override_ = mode; }
    // skip-eval arms zc0 / zc1: -1 = EXTENSA_Q8_ZC, 0 = off, 1 = on.
    void set_q8_zc_override(int mode) { q8_zc_override_ = mode; }
    // skip-eval arms lm0 / lm1 and tg0 / tg1: -1 = EXTENSA_LMHEAD_GRAPH / EXTENSA_TAIL_GRAPH, 0 = off, 1 = on.
    void set_lmhead_graph_override(int mode) { lm_override_ = mode; }
    void set_tail_graph_override(int mode) { tg_override_ = mode; }
    // skip-eval arms lf0 / lf1 / lf2: first graphed verify layer (-1 = EXTENSA_LAYER_GRAPH_FROM).
    void set_layer_graph_from_override(int from) { lf_override_ = from; }
    // skip-eval arms cg0 / cg1: -1 = EXTENSA_COMMIT_GRAPH, 0 = off, 1 = on.
    void set_commit_graph_override(int mode) { cg_override_ = mode; }
    bool moe_det() const { return moe_det_; }

    // Optional NVMe-backed disk persistence for Radix Prefix Cache checkpoints (>= 2,048 tokens).
    bool configure_disk_prefix_cache(const DiskPrefixCacheOptions& opts,
                                     uint64_t model_fingerprint,
                                     std::string& err);
    bool disk_prefix_cache_enabled() const { return disk_cache_.enabled(); }
    // Flush active live state + all leaf (deepest, non-superseded) RAM checkpoints >= min_persist_tokens to disk.
    // Called on --idle-sleep, clean shutdown (SIGTERM/SIGINT), and end of CLI generate when disk cache is enabled.
    bool flush_disk_prefix_cache(std::string& err, uint32_t* out_flushed = nullptr);

    // Sample next token from the current logits buffer (optionally constrained by JSON Schema grammar or tool_choice).
    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err,
                     const server::JsonGrammarRunner* grammar = nullptr,
                     server::ToolChoiceRunner* tool_choice = nullptr);

    // Run one lossless DFlash2 draft + target verify + fast GPU rollback + commit round.
    // `anchor_tok` is the already-sampled token sitting at `pos_` (not yet forwarded through target).
    // Appends 1..min(block_size, max_new_tokens) newly emitted tokens to `out_tokens` (stopping at EOS/EOT).
    // When `grammar` or `tool_choice` is non-null and active, uses forced-token speculation + valid-token masking.
    bool speculative_step(int32_t anchor_tok,
                          uint32_t max_new_tokens,
                          const SamplingParams& params,
                          const std::vector<int32_t>& recent_tokens,
                          std::vector<int32_t>& out_tokens,
                          std::string& err,
                          server::JsonGrammarRunner* grammar = nullptr,
                          server::ToolChoiceRunner* tool_choice = nullptr);

    // Read current logits [vocab_size] to host (for diagnostics/tests).
    bool copy_logits_to_host(std::vector<float>& out_logits, std::string& err);
    // Rows [0, rows) of the logits buffer (verify-mode forward_chunk without fused lm_head writes one row per token).
    bool copy_logits_rows_to_host(std::vector<float>& out_logits, uint32_t rows, std::string& err);

    int32_t current_pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    const AutoFitResult& auto_fit_result() const { return auto_fit_result_; }
    bool q4_kv() const { return q4_kv_; }
    bool gdn_state_fp16() const { return gdn_state_fp16_; }
    uint32_t active_expert_slots() const { return active_expert_slots_; }
    uint32_t max_kv_pages() const { return max_kv_pages_; }
    uint32_t allocated_kv_pages() const { return allocated_kv_pages_; }
    uint32_t vram_kv_pages() const { return vram_kv_pages_; }
    uint32_t host_kv_pages() const { return host_kv_pages_; }
    uint32_t free_host_kv_pool_pages() const { return static_cast<uint32_t>(free_host_kv_pool_.size()); }
    uint32_t nvme_spilled_pages() const { return nvme_spilled_pages_; }
    uint32_t nvme_stage_slot_count() const { return static_cast<uint32_t>(nvme_stage_slots_.size()); }
    uint64_t runtime_vram_bytes() const { return runtime_vram_.capacity(); }
    uint64_t idx_scores_cap_blocks() const { return d_idx_scores_cap_blocks_; }
    bool has_nvme_spilled_kv() const { return nvme_spilled_pages_ > 0u; }
    // Demand page-in of NVMe-spilled cold KV layer slices selected by QSA indexer top-k.
    // Fast-path no-op (single untaken branch) when nvme_spilled_pages_ == 0.
    // When d_cells == nullptr, stages all NVMe-spilled pages <= (max_token_pos >> 10).
    bool stage_nvme_kv_pages(uint32_t qsa_layer,
                             const int32_t* d_cells,
                             uint32_t count,
                             bool compact_blocks,
                             uint32_t max_token_pos,
                             std::string& err);
    bool ensure_kv_pages(uint32_t needed_tokens, std::string& err, bool allow_spill_unwritten = false);
    bool release_kv_pages(std::string& err, bool reclaim_host_pool = true);
    kernels::QsaKvView kv_view(uint32_t qsa_layer) const {
        return kernels::QsaKvView{d_kv_page_ptrs_, qsa_layer, d_idx_page_ptrs_, q4_kv_, /*idx_fp8=*/true};
    }
    uint64_t kv_page_bytes() const { return kv_view(0u).page_bytes(); }
    uint64_t kv_layer_stride() const { return kv_view(0u).layer_stride(); }
    uint64_t kv_idx_pool_off() const { return kv_view(0u).idx_pool_off(); }
    uint32_t kv_slots_per_page() const { return kv_view(0u).slots_per_page(); }
    uint64_t kv_idx_layer_stride() const { return kv_view(0u).idx_layer_stride(); }
    uint64_t kv_idx_page_bytes() const { return kv_view(0u).idx_page_bytes(); }
    uint32_t kv_idx_pages_per_chunk() const { return kv_view(0u).idx_pages_per_chunk(); }
    uint32_t kv_idx_slots_per_chunk() const { return kv_view(0u).idx_slots_per_chunk(); }
    uint32_t ple_cache_entries() const { return ple_cache_layout_.entries; }
    uint32_t ple_cache_mb() const { return ple_cache_layout_.cache_mb; }
    RadixCacheStats radix_cache_stats() const {
        RadixCacheStats st = radix_cache_.stats();
        disk_cache_.fill_stats(st);
        return st;
    }
    const PrefixLogitCache& prefix_logit_cache() const { return prefix_logit_cache_; }
    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }
    void set_profile(bool enabled) { profile_ = enabled; }
    // EXTENSA_MOE_SKIP policy (moe_skip.hpp); read from the environment at init, default off. Settable between requests.
    bool set_moe_skip(const MoeSkipPolicy& p, std::string& err);
    const MoeSkipPolicy& moe_skip() const { return moe_skip_; }
    // EXTENSA_LAYER_GRAPH counters: graph launches, in-place updates, instantiations, captured nodes.
    void layer_graph_stats(uint64_t& launches, uint64_t& updates, uint64_t& insts, uint64_t& nodes) const {
        launches = lg_launches_; updates = lg_updates_; insts = lg_instantiations_; nodes = lg_nodes_;
    }
    // Per-slot graph counters summed over slots [s0, s1): launches, instantiations, captured nodes (slots 0-39 =
    // verify layers, kLgSlotLmHead = final HC + lm_head, kLgSlotTail = per-layer MoE tail).
    void layer_graph_slot_stats(uint32_t s0, uint32_t s1, uint64_t& launches, uint64_t& insts, uint64_t& nodes) const {
        launches = insts = nodes = 0u;
        for (uint32_t i = s0; i < s1 && i < 64u; ++i) {
            launches += lg_slots_[i].launches; insts += lg_slots_[i].insts; nodes += lg_slots_[i].nodes;
        }
    }
    static constexpr uint32_t kLgSlotLmHead = 40u;
    static constexpr uint32_t kLgSlotTail = 41u;
    static constexpr uint32_t kLgSlotCommit = 42u;
    void set_spec_window(uint32_t w) { spec_window_ = std::clamp(w, 2u, kMaxVerifyWindow); }
    uint32_t spec_window() const { return spec_window_; }
    void set_spec_conf_thresh(float t) {
        spec_conf_thresh_ = std::clamp(t, 0.0f, 0.99f);
        spec_conf_override_ = true;
    }
    float spec_conf_thresh() const { return spec_conf_thresh_; }
    void set_spec_relaxed(float tau, float min_entropy = 1.2f) {
        spec_relaxed_.tau = (tau > 0.0f) ? tau : 0.0f;
        spec_relaxed_.min_entropy = (min_entropy >= 0.0f) ? min_entropy : 0.0f;
        spec_relaxed_override_ = true;
    }
    SpecRelaxedConfig spec_relaxed() const {
        return spec_relaxed_override_ ? spec_relaxed_ : spec_relaxed_from_env();
    }
    CrossRequestSuffixCache& suffix_cache() { return suffix_cache_; }
    const CrossRequestSuffixCache& suffix_cache() const { return suffix_cache_; }
    void record_suffix_cache_output(const int32_t* tokens, size_t count) {
        suffix_cache_.record_output(tokens, count);
    }

    // Pre-warm the Unified VRAM Expert Cache from a saved 40x256 hot-expert profile (.extensa-warm-cache.bin).
    // Returns false only on CUDA error (missing file returns true with *out_loaded = 0).
    bool load_warm_profile(const std::string& path, std::string& err, uint32_t* out_loaded = nullptr);
    // Blend observed session expert frequencies into `path` (atomic write via .tmp + rename).
    bool save_warm_profile(const std::string& path, std::string& err) const;

private:
    bool fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                              uint8_t* dst_2048,
                              std::string& err);
    bool fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                    uint32_t n_tok,
                                    uint8_t* dst_fp8,
                                    std::string& err);
    // Start reading the next verify anchor's PLE rows into the RAM row cache on ple_worker_ while the drafter runs
    // (EXTENSA_PLE_ANCHOR_PREFETCH=0 disables). Every main-thread PLE user calls ple_anchor_prefetch_wait() first.
    void ple_anchor_prefetch_submit(int32_t anchor_tok);
    // Verify prologue steps that do not depend on the drafted tokens, run while the draft graph executes
    // (EXTENSA_PRE_VERIFY_HOOK=0 disables). forward_chunk() repeats them; they are no-ops when already done.
    void pre_verify_during_draft();
    bool sync_expert_map_for_verify(bool verify_mode, std::string& err, bool allow_block);
    std::string pre_verify_err_;
    bool ple_anchor_prefetch_wait(std::string& err);
    bool run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready = false);
    bool run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready = false,
                                   uint16_t* mixed_f16_out = nullptr, bool inject_ready = false,
                                   bool inject_std_order = false, uint8_t* q8pkt16_dev = nullptr,
                                   bool* q8pkt16_written = nullptr);
    bool resolve_and_run_moe(uint32_t layer_idx, std::string& err);
    bool resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode = false,
                                   bool pre_moe_graphed = false, bool mlp_x_f16_ready = false);
    bool forward_chunk(const int32_t* token_ids,
                       uint32_t batch,
                       bool compute_last_logits,
                       std::string& err,
                       bool verify_mode = false,
                       bool greedy_verify = false,
                       int32_t* verify_argmax_out_dev = nullptr,
                       int32_t* verify_topk_ids_dev = nullptr,
                       float* verify_topk_vals_dev = nullptr,
                       uint32_t verify_topk_k = 0,
                       uint32_t branch_split = 0u,
                       const uint16_t* vision_embs_bf16 = nullptr,
                       uint32_t* vision_cursor = nullptr,
                       uint32_t vision_emb_count = 0u,
                       const int32_t* d_mrope_pos3d_all = nullptr,
                       TreeSpecDesc tree = {});
    bool forward_prefill_gpu(const int32_t* token_ids,
                             uint32_t batch,
                             bool compute_last_logits,
                             std::string& err,
                             CancelCheck cancel = {},
                             bool* out_cancelled = nullptr,
                             const uint16_t* vision_embs_bf16 = nullptr,
                             uint32_t* vision_cursor = nullptr,
                             uint32_t vision_emb_count = 0u,
                             const int32_t* d_mrope_pos3d_all = nullptr,
                             bool defer_restore = false);
    // Safety net for >4K chunked prefill: restores any deferred low-water tail slots from host
    // so cancellation, error, reset, or tiny-VRAM fallback exits never leave corrupted resident experts.
    bool flush_deferred_borrowed_slots(std::string& err);
    bool rollback_verify_state(uint32_t accepted,
                               int32_t base_pos,
                               int32_t base_prev1,
                               int32_t base_prev2,
                               size_t base_hist_size,
                               const int32_t* verify_ids,
                               void* target_stream,
                               std::string& err);
    bool wait_commit_on_stream(std::string& err);
    bool sync_commit_stream(std::string& err);

    Qwen4Weights* w_{nullptr};
    DFlash2Drafter* drafter_{nullptr};
    Qwen4VisionEncoder vision_;
    uint32_t max_ctx_{4096};
    int32_t pos_{0};
    int32_t rope_delta_{0};
    bool has_multimodal_history_{false};
    std::vector<ImageSpanKey> history_image_spans_;
    int32_t prev_tok1_{-1};
    int32_t prev_tok2_{-1};
    std::vector<int32_t> history_tokens_;

    // Stage 6A: Zero-VRAM O(1) Online Suffix Automaton (SAM) over full committed history (up to 256K tokens!)
    // Finds the EXACT longest repeated suffix of arbitrary length (not just 4/6-gram!) in O(1) amortized time!
    struct SamState {
        int32_t link{-1};
        int32_t len{0};
        int32_t last_pos{-1};
        int32_t k0{-1}, v0{-1};
        int32_t k1{-1}, v1{-1};
        int32_t overflow{-1};
    };
    std::vector<SamState> sam_nodes_;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> sam_overflow_;
    int32_t sam_last_{0};
    int32_t sam_find_edge(int32_t state, int32_t tok) const;
    void sam_set_edge(int32_t state, int32_t tok, int32_t dst);
    void sam_extend(int32_t tok, int32_t pos);
    bool sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    bool sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    // Longest suffix of history + anchor (+ toks[0..j]) that occurs earlier in the history: out_ml_anchor, out_ml[j].
    void sam_match_lengths(int32_t anchor_tok, const int32_t* toks, uint32_t n, uint32_t& out_ml_anchor,
                           uint32_t* out_ml) const;
    void ngram_clear();
    void ngram_index_range(size_t begin_idx, size_t end_idx);
    void ngram_rebuild();

    // Phase 8/13A Elastic Demand-Paged KV + Compressed FP8 Pooled QSA Indexer + NVMe Cold-KV Spill
    bool open_nvme_spill_file(std::string& err);
    void close_nvme_spill_file();
    bool write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err);
    bool read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err);
    bool alloc_nvme_stage_chunk(std::string& err);
    void release_nvme_stage_chunks();
    void trim_host_kv_pool(uint32_t keep_pages = 0u);
    // Dynamic pinning (Windows): run-time pinned allocations that give back expert slabs when refused (see engine_init.cpp).
    bool alloc_pinned_mapped_dyn(void*& host, void*& dev, uint64_t bytes, std::string& err);
    bool alloc_pinned_small_dyn(void*& host, uint64_t bytes, std::string& err);
    bool unpin_one_expert_slab();
    void repin_expert_slabs(const char* why);
    bool read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err);
    bool write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err);

    // Multi-branch deduplicated Radix Tree prefix cache (shares immutable 1,024-token KV pages across branches!)
    bool save_checkpoint_entry(std::string& err, bool force_streaming_flush = false, bool* out_stream_saved = nullptr);
    bool restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err);
    bool try_restore_disk_prefix(const std::vector<int32_t>& prompt,
                                 bool allow_exact,
                                 uint32_t min_len_exclusive,
                                 uint32_t& out_restored_tokens,
                                 std::string& err);
    bool save_multimodal_checkpoint_entry(std::string& err);
    PrefixCheckpoint* find_longest_multimodal_checkpoint(const std::vector<int32_t>& prompt,
                                                         const std::vector<ImageSpanKey>& prompt_spans,
                                                         bool allow_exact = false);
    static constexpr uint32_t kMaxCheckpoints = 64;
    static constexpr uint32_t kMaxMultimodalCheckpoints = 4;
    static constexpr uint32_t kMaxVisionEmbCacheEntries = 64;
    static constexpr uint64_t kMaxVisionEmbCacheBytes = 256ull << 20;  // 256 MiB RAM cap for BF16 vision embeddings
    static constexpr uint64_t kMaxCheckpointRamBytes = 1536ull << 20;  // 1.5 GiB unique-RAM cap (laptop-safe)
    static constexpr uint32_t kLazyStreamMinNewTokens = 16384u;
    static constexpr int64_t kLazyStreamMinIntervalSec = 60;
    struct VisionEmbCacheEntry {
        ImageGridTHW grid;
        uint64_t hash_lo{0};
        uint64_t hash_hi{0};
        uint32_t token_count{0};
        std::vector<uint16_t> embeddings_bf16;
        uint64_t last_used_seq{0};
    };
    RadixPrefixCache radix_cache_;
    std::vector<std::unique_ptr<PrefixCheckpoint>> multimodal_checkpoints_;
    std::vector<VisionEmbCacheEntry> vision_emb_cache_;
    uint64_t vision_emb_lru_seq_{0};
    DiskPrefixCache disk_cache_;
    PrefixLogitCache prefix_logit_cache_{kMaxCheckpoints};
    std::string disk_cache_dir_;
    uint64_t disk_cache_fingerprint_{0ull};
    bool has_stream_saved_{false};
    uint32_t last_stream_save_tokens_{0u};
    std::chrono::steady_clock::time_point last_stream_save_time_{};

    void* stream_{nullptr};
    void* copy_stream_{nullptr};
    void* commit_stream_{nullptr};
    // EXTENSA_Q8_STREAM=1 (opt-in): the CPU-expert activation quantize + D2H on their own stream (not behind promotion copies on
    // copy_stream_), completion in ev_q8_done_.
    void* q8_stream_{nullptr};
    void* ev_q8_done_{nullptr};
    // EXTENSA_PROMO_STREAM=1 (opt-in): background LRFU promotion copies (planner, head and layer-gated) on their own stream, so the
    // PCIe-split miss copies on copy_stream_ do not queue behind them. promo_cs() is the stream they use.
    void* promo_stream_{nullptr};
    void* promo_cs() const { return promo_stream_ != nullptr ? promo_stream_ : copy_stream_; }
    bool sync_copy_streams(std::string& err);
    void* ev_router_{nullptr};
    void* ev_a_{nullptr};
    void* ev_b_{nullptr};
    void* ev_gpu_done_{nullptr};
    void* ev_pre_h2d_{nullptr};
    void* ev_combine_done_{nullptr};
    void* ev_promo_wait_{nullptr};
    void* ev_promo_batch_done_{nullptr};
    void* ev_pcie_dma_done_{nullptr};
    void* ev_commit_fork_{nullptr};
    void* ev_commit_done_{nullptr};
    void* ev_arm_start_{nullptr};
    void* ev_arm_end_{nullptr};
    bool arm_probe_pending_{false};
    uint32_t arm_probe_hits_{0u};
    bool commit_pending_{false};
    bool profile_{false};
    uint32_t spec_window_{8};
    float spec_conf_thresh_{0.18f};
    bool spec_conf_override_{false};
    SpecRelaxedConfig spec_relaxed_{};
    bool spec_relaxed_override_{false};
    CrossRequestSuffixCache suffix_cache_{};
    std::vector<int32_t> suffix_req_buf_;
    int32_t suffix_req_last_pos_{-1};
    bool vram_reclaim_{true};
    bool cache_policy_v2_{true};
    uint32_t decode_pcie_stage_slots_{0u};
    uint32_t promo_max_burst_{72u};
    uint32_t decode_pcie_min_cnt_{4u};
    uint64_t round_decode_hits_{0};
    uint64_t round_decode_misses_{0};
    float decode_miss_ema_{0.25f};
    uint32_t draft_oov_rej_{0};
    uint32_t draft_oov_rounds_{0};
    // Track B1: Dual-stratum 7-warp online calibration ({0.45..1.05} dual / {0.55..1.15} legacy)
    // for (p=0, H<1.2 / H>=1.2) and (p>=1, H<1.2 / H>=1.2)
    std::array<std::array<float, kStochBetaGridSize>, 4> stoch_beta_ema_{};
    float stoch_beta_low_{0.75f};
    float stoch_beta_high_{0.85f};
    float stoch_beta_low_p1_{0.75f};
    float stoch_beta_high_p1_{0.85f};
    AsyncPleWorker ple_worker_;
    struct PleAnchorPrefetch {
        Qwen4Engine* engine{nullptr};
        uint64_t rows[Qwen4A3BShape::kPleNumHeads]{};
        uint8_t dst[Qwen4A3BShape::kPleEmbedDim]{};
    };
    PleAnchorPrefetch ple_anchor_pf_{};
    bool ple_anchor_pf_pending_{false};
    std::mt19937_64 rng_{42};
    EngineStats stats_{};
    ops::CpuNvfp4Pool cpu_pool_;
    ops::VkIgpuNvfp4 vk_igpu_;
    bool igpu_enabled_{false};
    uint32_t igpu_min_u_{8};
    float igpu_frac_{0.45f};
    ops::BlasContext blas_;
    DecodeGraphManager decode_graphs_;
    // EXTENSA_LAYER_GRAPH (sm_61 verify): each layer's segment from layer start to the router wait (pre-MoE, router,
    // shared expert, GPU hits) is stream-captured every round and replayed as one graph; cudaGraphExecUpdate keeps
    // the instantiated exec in step with the captured kernels and parameters, so the GPU runs exactly the eager work.
    struct LayerGraphSlot {
        void* exec[4]{};
        uint32_t age[4]{};
        uint64_t launches{0}, insts{0}, nodes{0};
    };
    LayerGraphSlot lg_slots_[64]{};
    bool lg_capturing_{false};
    bool lg_failed_{false};
    int lg_override_{-1};
    int q8_zc_override_{-1};
    int lm_override_{-1};
    int tg_override_{-1};
    int lf_override_{-1};
    int cg_override_{-1};
    bool tg_on_{false};  // this verify call graphs each layer's MoE tail (EXTENSA_TAIL_GRAPH)
    bool lg_tail_next_{false};
    uint32_t lg_from_{2};
    void* lg_fork_stream_{nullptr};
    void* lg_cap_stream_{nullptr};  // stream of the active capture
    uint32_t lg_layer_{0};
    uint32_t lg_tick_{0};
    uint32_t lg_warm_calls_{0};
    void* ev_lg_join_{nullptr};
    uint64_t lg_launches_{0}, lg_updates_{0}, lg_instantiations_{0}, lg_nodes_{0};
    bool layer_graph_begin(uint32_t layer, std::string& err, void* stream = nullptr);  // stream: default stream_
    bool layer_graph_end_launch(std::string& err);
    void layer_graph_abort();
    void layer_graph_release();

    VramArena runtime_vram_;

    // Recurrent & KV state buffers (zeroed on reset())
    // Layout: [d_gdn_state_[0..29]] followed contiguously by [d_small_state_base_: conv_hist, ple_hist, idx_tail].
    uint64_t state_zero_bytes_{0};
    uint64_t gdn_state_total_bytes_{0};
    uint64_t small_state_bytes_{0};
    uint64_t gdn_conv_layer_stride_floats_{0};
    uint64_t idx_tail_total_bytes_{0};
    uint64_t idx_tail_snap_stride_bytes_{0};
    uint8_t* d_state_base_{nullptr};
    uint8_t* d_small_state_base_{nullptr};
    uint8_t* d_idx_tail_base_{nullptr};
    bool gdn_state_fp16_{true};
    std::array<void*, Qwen4A3BShape::kNumGdnLayers> d_gdn_state_{};
    std::array<float*, Qwen4A3BShape::kNumGdnLayers> d_gdn_conv_hist_{};
    float* d_ple_hist_{nullptr};
    std::array<float*, Qwen4A3BShape::kNumQsaLayers> d_idx_tail_{};
    std::array<uint64_t, Qwen4A3BShape::kNumQsaLayers> idx_tail_off_{};
    // Phase 8/13A Elastic Demand-Paged KV + Stage 6B VRAM-Resident Pooled QSA Indexer + NVMe Cold-KV Spill
    struct KvPageMeta {
        bool in_vram{false};
        uint32_t vram_slab{0};           // 0-based slab index from top of expert_cache_vram
        void* host_ptr{nullptr};         // non-null when backed by GPU-mapped pinned host RAM
        uint8_t* dev_ptr{nullptr};
        uint8_t* idx_vram_ptr{nullptr};  // non-null compact 0.32 MiB VRAM pooled-k page when KV page spilled!
        void* idx_host_ptr{nullptr};     // rare pinned-mapped idx fallback when VRAM idx pool is exhausted
        int32_t nvme_slot{-1};           // >= 0 when cold KV page is spilled to unlinked NVMe temp file
    };
    struct NvmeStageChunk {
        void* host_ptr{nullptr};         // (kNumQsaLayers - 1 + kNvmeStageChunkSlots) * layer_stride, pinned+mapped
        uint8_t* dev_ptr{nullptr};
        uint64_t layer_stride{0};
    };
    struct NvmeStageSlot {
        uint8_t* host_ptr{nullptr};      // chunk.host_ptr + (kNumQsaLayers - 1 + local_idx) * layer_stride
        uint8_t* chunk_dev_base{nullptr};
        uint32_t local_idx{0};
        int32_t page_id{-1};
        int32_t qsa_layer{-1};
        uint64_t last_used{0};
        uint64_t pinned_gen{0};
    };
    uint32_t max_kv_pages_{0};
    AutoFitResult auto_fit_result_{};
    uint32_t allocated_kv_pages_{0};
    uint32_t vram_kv_pages_{0};
    uint32_t vram_kv_page_cap_{32};
    bool nvme_spill_enabled_{true};
    uint32_t host_kv_page_cap_{UINT32_MAX};  // UINT32_MAX = auto (>= 4 GiB MemAvailable headroom)
    uint32_t host_kv_pages_{0};
    uint32_t nvme_spilled_pages_{0};
    uint32_t nvme_next_slot_{0};
    std::array<uint64_t, 16> nvme_page_mask_{};
#ifdef _WIN32
    void* nvme_spill_handle_{nullptr};
#else
    int nvme_spill_fd_{-1};
#endif
    std::vector<NvmeStageChunk> nvme_stage_chunks_;
    std::vector<NvmeStageSlot> nvme_stage_slots_;
    std::vector<int32_t> nvme_page_layer_to_slot_;
    uint64_t nvme_lru_tick_{0};
    uint64_t nvme_stage_gen_{0};
    std::string nvme_spill_dir_;
    std::vector<int32_t> h_nvme_cells_buf_;
    std::vector<uint8_t> h_nvme_spill_bounce_;
    bool q4_kv_{false};
    uint32_t active_expert_slots_{0};
    // >4K chunked prefill low-water mark: while restore is deferred between 4K chunks, slots
    // [deferred_active_slots_ .. active_expert_slots_-1] hold scratch; 0xFFFFFFFF = clean.
    uint32_t deferred_active_slots_{0xFFFFFFFFu};
    uint8_t** d_kv_page_ptrs_{nullptr};
    uint8_t** h_kv_page_ptrs_{nullptr};
    uint8_t** d_idx_page_ptrs_{nullptr};
    uint8_t** h_idx_page_ptrs_{nullptr};
    std::vector<KvPageMeta> kv_pages_;
    std::vector<std::pair<void*, uint8_t*>> free_host_kv_pool_;
    std::vector<uint8_t*> free_idx_vram_pool_;
    float* d_idx_scores_static_{nullptr};
    uint64_t d_idx_scores_static_cap_blocks_{0};
    uint64_t d_idx_scores_cap_blocks_{0};
    uint32_t d_idx_scores_borrowed_slots_{0};
    VramArena idx_scores_dyn_vram_;

    // Scratch activation buffers
    uint16_t* d_emb_bf16_{nullptr};
    float* d_R_{nullptr};
    float* d_xn_{nullptr};
    float* d_hc_lo_{nullptr};
    float* d_hc_gate_{nullptr};
    float* d_hc_inject_{nullptr};
    float* d_mixed_{nullptr};
    float* d_block_out_{nullptr};

    uint8_t* d_ple_raw_fp8_{nullptr};
    float* d_ple_emb_{nullptr};
    float* d_ple_key_raw_{nullptr};
    float* d_ple_key_{nullptr};
    float* d_ple_val_{nullptr};
    float* d_ple_query_{nullptr};
    float* d_ple_gated_{nullptr};
    float* d_ple_norm_{nullptr};

    float* d_gdn_qkv_in_{nullptr};
    float* d_gdn_qkv_{nullptr};
    float* d_gdn_z_{nullptr};
    float* d_gdn_alpha_{nullptr};
    float* d_gdn_beta_in_{nullptr};
    float* d_gdn_gate_{nullptr};
    float* d_gdn_beta_{nullptr};
    float* d_gdn_attn_{nullptr};
    float* d_gdn_out_{nullptr};

    float* d_qsa_qfull_{nullptr};
    float* d_qsa_k_{nullptr};
    float* d_qsa_v_{nullptr};
    float* d_qsa_q_{nullptr};
    float* d_qsa_attn_{nullptr};
    float* d_idx_qk_{nullptr};
    float* d_idx_scores_{nullptr};
    int32_t* d_idx_cells_{nullptr};

    float* d_router_logits_{nullptr};
    int32_t* d_router_ids_{nullptr};
    float* d_router_weights_{nullptr};
    float* d_shared_gate_{nullptr};
    float* d_shared_up_{nullptr};
    float* d_shared_inter_{nullptr};
    float* d_shared_out_{nullptr};
    float* d_shared_gate_scalar_{nullptr};
    float* d_moe_inter_{nullptr};
    const uint8_t** d_slot_ptrs_{nullptr};
    float* d_hit_weights_{nullptr};
    float* d_cpu_moe_out_{nullptr};
    uint8_t* d_miss_staging_{nullptr};  // fallback if cache_slots < 8

    float* d_logits_{nullptr};
    int32_t* d_argmax_id_{nullptr};

    // DFlash2 + Stage 6A SAM verify rollback buffers (Stage 4 R4 immutable GDN state/conv/PLE -> V=16 fits cleanly!)
    static constexpr uint32_t kMaxVerifyWindow = 16;
    static constexpr uint32_t kMaxLogitsRows = 8;  // SAM V=9..16 uses fused argmax (never touches d_logits_!)
    static constexpr uint32_t kMaxDraftRows = 16;  // >= DFlash2 block_size-1 upper bound (dflash2.cpp:69)
    uint64_t gdn_state_layer_stride_elems_{0};
    std::array<uint8_t*, kMaxVerifyWindow - 1> d_verify_idx_tail_snaps_{};
    float* d_verify_gdn_conv_in_{nullptr};  // [30, 8, 8192] raw pre-conv QKV inputs (7.5 MiB)
    float* d_verify_ple_norm_{nullptr};     // [8, 8192] raw pre-conv PLE norm inputs (0.25 MiB)
    float* d_verify_gdn_qkv_{nullptr};      // [30, 8, 8192] (nullptr when EXTENSA_VRAM_RECLAIM=1 -> -15 MiB!)
    const float** d_gdn_conv_w_ptrs_{nullptr};  // [30] device pointers to lw.gdn_conv1d for inline GDN commit
    float* d_verify_gdn_gate_{nullptr};     // [30, 8, 32]
    float* d_verify_gdn_beta_{nullptr};     // [30, 16, 32]
    float* d_verify_qsa_idx_k_{nullptr};    // [10, 16, 128] raw indexer keys for exact Branch B commit (80 KB)
    int32_t* d_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* d_verify_res_{nullptr};
    int32_t* d_verify_draft_ids_{nullptr};
    int32_t* d_pen_ids_{nullptr};
    uint32_t* d_pen_counts_{nullptr};

    // Grouped GPU MoE scratch (Stage 4 R2+R5: kMaxPrefillBatch 32->16, d_w_bf16_scratch_ borrowed during GPU prefill!)
    float* d_b_moe_inter_{nullptr};         // [16 * 8, 512]
    const uint8_t** d_g_unique_slots_{nullptr};
    uint32_t* d_g_unique_off_{nullptr};
    uint32_t* d_g_unique_cnt_{nullptr};
    uint32_t* d_g_pair_tok_{nullptr};
    float* d_g_pair_w_{nullptr};
    // Phase 4: Selective decode PCIe miss-splitting staging slots + dedicated 6 KB grouped metadata
    static constexpr uint32_t kDecodePcieStageSlots = 4u;
    static constexpr uint32_t kMaxDecodePciePerLayer = 8u;
    uint8_t* d_decode_pcie_stage_{nullptr};
    const uint8_t** d_p_unique_slots_{nullptr};
    uint32_t* d_p_unique_off_{nullptr};
    uint32_t* d_p_unique_cnt_{nullptr};
    uint32_t* d_p_pair_tok_{nullptr};
    float* d_p_pair_w_{nullptr};
    // EXTENSA_CPU_CHECK=1 (measure) / =2 (measure and substitute the GPU result): scratch + counters.
    uint32_t cpu_check_mode_{0u};
    uint8_t* d_chk_stage_{nullptr};   // one expert slot
    uint8_t* d_chk_meta_{nullptr};    // 6 KB grouped metadata (same layout as d_p_meta)
    float* d_chk_out_{nullptr};       // 16 x 2048 f32
    float* d_chk_inter_{nullptr};     // single-token path inter scratch
    uint8_t* h_chk_bounce_{nullptr};  // pinned bounce for stage copies of unpinned arena slots
    struct CpuCheckStats {
        uint64_t experts{0}, vals{0}, diff{0}, diff_f16{0};
        double max_abs{0}, max_rel{0}, sum_l2num{0}, sum_l2den{0}, max_rel_vec{0};
        uint64_t g_vals{0}, g_diff_tok{0}, g_diff_var{0};
        double g_max_abs_tok{0}, g_max_abs_var{0};
        uint64_t layer_calls{0};
    } chk_;
    bool cpu_check_alloc(std::string& err);
    void cpu_check_report(const char* why) const;
    // EXTENSA_CPU_ASYNC (default 1): verify-layer CPU experts run asynchronously; the CPU-result copy kernel waits
    // on h_cpu_done_flag_ and the host joins the job before it waits for the next router result.
    void finish_cpu_async();
    bool cpu_async_{true};
    // EXTENSA_MOE_DET (default on, =0 off): grouped MoE down sums in an int64 fixed-point accumulator (16 x 2048),
    // so the order of the atomics no longer changes the result; flushed to d_b_block_out_ before each combine.
    bool moe_det_{true};
    unsigned long long* d_moe_det_acc_{nullptr};
    uint32_t cpu_async_seq_{0u};
    volatile uint32_t* h_cpu_done_flag_{nullptr};  // [0] = last completed sequence, [1] = GPU wait timeout marker
    bool cpu_check_batch(const uint8_t* const* m_slots, const uint32_t* m_off, const uint32_t* m_cnt, uint32_t n,
                         const uint32_t* m_ptok, const float* m_pw, uint32_t batch, bool q8_path,
                         std::string& err);
    bool cpu_check_single(const uint8_t* const* slots, const float* w, uint32_t n, std::string& err);
    // Stage one expert slot into d_chk_stage_. Fully-pinned ranges go straight through the arena's
    // boundary-safe copier; unpinned/partially-pinned ranges bounce via h_chk_bounce_ (raw cudaMemcpyAsync
    // across a registered+pageable boundary is rejected with invalid argument on this driver).
    bool chk_stage(const uint8_t* sl, std::string& err);
    // Stage 5B: Device-side MoE route planner mirror (40 KB, synced only at round boundaries!)
    int32_t* d_expert_to_slot_{nullptr};
    uint32_t* d_num_unique_hits_{nullptr};
    bool device_expert_map_dirty_{true};

    // Batched chunk/verify scratch (allocated inside runtime_vram_, up to kMaxPrefillBatch=16 tokens)
    static constexpr uint32_t kMaxPrefillBatch = 16;
    static constexpr uint32_t kMaxDecodeChunk = 8;
    uint16_t* d_x_bf16_scratch_{nullptr};  // 16 x 8192 BF16 (also reused for NVFP4 x_f16)
    uint16_t* d_b_emb_bf16_{nullptr};      // 32 x 2048 BF16
    uint8_t* d_b_ple_fp8_{nullptr};        // 32 x 2048 FP8
    float* d_b_R_{nullptr};                // 32 x 8192
    float* d_b_xn_{nullptr};               // 32 x 8192
    float* d_b_hc_lo_{nullptr};            // 32 x 256
    float* d_b_hc_gate_{nullptr};          // 32 x 8192
    float* d_b_hc_inject_{nullptr};        // 32 x 4
    float* d_b_mixed_{nullptr};            // 32 x 2048
    float* d_b_block_out_{nullptr};        // 32 x 2048
    float* d_b_tmp8192_{nullptr};          // 32 x 8192 (reused for ple_key/query/gated/norm, gdn_qkv, qsa_qfull)
    float* d_b_tmp4096_{nullptr};          // 32 x 4096 (reused for gdn_z, gdn_attn, gdn_out, qsa_attn)
    float* d_b_tmp2048_{nullptr};          // 32 x 2048 (reused for ple_emb, ple_val, shared_out, cpu_moe_out)
    float* d_b_tmp512_{nullptr};           // 32 x 640  (reused for qsa_k, qsa_v, idx_qk, shared_gate/up/inter)
    float* d_b_tmp512_b_{nullptr};         // 32 x 512  (second 512-wide slot for qsa_v / shared_up)
    float* d_b_tmp512_c_{nullptr};         // 32 x 512  (third 512-wide slot for shared_inter)
    float* d_b_small_a_{nullptr};          // 32 x 256  (reused for gdn_alpha, router_logits)
    float* d_b_small_b_{nullptr};          // 32 x 32   (reused for gdn_beta, shared_gate_scalar)
    int32_t* d_b_router_ids_{nullptr};     // 32 x 8
    float* d_b_router_weights_{nullptr};   // 32 x 8
    const uint8_t** d_b_slot_ptrs_{nullptr}; // 32 x 8
    float* d_b_hit_weights_{nullptr};        // 32 x 8
    uint8_t* d_b_q8_pkt_{nullptr};           // B7: 16 x (128 * 24B) contiguous GPU-quantized Q8_16 D2H packet (48 KB)
    // EXTENSA_Q8PKT_FOLD: this layer's MLP HC up/mix kernel wrote the Q8_16 packet straight into h_b_q8_pkt_ (mapped),
    // so resolve_and_run_moe_batch skips the copy_stream_ quantize + D2H (consumed and cleared there).
    bool q8pkt_folded_{false};

    // Persistent pinned host batch buffers (for safe async H2D/D2H during forward_batch)
    int32_t* h_b_ids_{nullptr};            // 32 x 8
    MoeSkipPolicy moe_skip_{};
    bool freeze_residency_{false};
    struct ForkPoint {
        bool valid{false};
        std::vector<uint8_t> state_bytes;
        std::vector<uint8_t> ring_bytes;
        std::vector<int32_t> tokens;
        int32_t pos{0};
        int32_t rope_delta{0};
        int32_t prev1{-1};
        int32_t prev2{-1};
        uint32_t active_slots{0};
        uint32_t free_cursor{0};
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        std::vector<float> lrfu;
        double inv_decay{1.0};
        uint64_t step{0};
        std::vector<uint8_t> miss_seen;
        std::vector<uint32_t> slot_last_hit;
        std::vector<uint32_t> promo_queue;
        std::vector<uint32_t> promo_backlog;
        std::vector<uint8_t> promo_queued;
        std::vector<uint32_t> last_miss_step;
        uint32_t rounds_since_prefill{0};
        uint32_t bookkeep_counter{0};
        float miss_ema{0.25f};
    };
    ForkPoint fork_{};
    float* h_skip_logits_{nullptr};  // mapped [kMaxVerifyWindow x 256] router logits for EXTENSA_MOE_SKIP sub=1
    void* d_skip_logits_{nullptr};
    float* h_b_weights_{nullptr};          // 32 x 8
    const uint8_t** h_b_slot_ptrs_{nullptr}; // 32 x 8
    float* h_b_hit_weights_{nullptr};      // 32 x 8
    const uint8_t** h_g_unique_slots_{nullptr};
    uint32_t* h_g_unique_off_{nullptr};
    uint32_t* h_g_unique_cnt_{nullptr};
    uint32_t* h_g_pair_tok_{nullptr};
    float* h_g_pair_w_{nullptr};
    const uint8_t** h_p_unique_slots_{nullptr};
    uint32_t* h_p_unique_off_{nullptr};
    uint32_t* h_p_unique_cnt_{nullptr};
    uint32_t* h_p_pair_tok_{nullptr};
    float* h_p_pair_w_{nullptr};
    int32_t* h_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* h_verify_res_{nullptr};
    int32_t* h_verify_draft_ids_{nullptr};
    float* h_b_mixed_{nullptr};            // 32 x 2048 (256 KB)
    float* h_b_cpu_out_{nullptr};          // 32 x 2048 (256 KB)
    uint8_t* h_b_q8_pkt_{nullptr};         // B7: 16 x 3072B contiguous pinned Q8_16 activation packet (48 KB)
    uint16_t* h_b_cpu_out_f16_{nullptr};   // B7: 16 x 2048 FP16 CPU partial output return (64 KB)
    uint16_t* h_b_emb_{nullptr};           // 32 x 2048 (128 KB)
    uint8_t* h_b_ple_fp8_{nullptr};        // 32 x 2048 (64 KB)

    // Small pinned host buffers for fast async transfers
    void* h_pinned_block_{nullptr};
    // Device address of h_pinned_block_ (nullptr when unmapped or EXTENSA_ZC_SMALL=0): the per-layer verify router
    // result and CPU-expert return go through a copy kernel instead of the copy engine.
    uint8_t* d_pinned_map_{nullptr};
    void* pinned_dev(const void* host) const {
        return d_pinned_map_ + (static_cast<const uint8_t*>(host) - static_cast<const uint8_t*>(h_pinned_block_));
    }
    void* h_mega_pinned_{nullptr};  // Lazy pinned host block for layerwise GPU prefill (grows up to 16K mega-batch)
    uint64_t h_mega_pinned_bytes_{0};
    uint16_t* h_prefill_cpu_mixed_{nullptr};  // Lazy pinned [cap_toks, 2048] BF16 activations for hybrid CPU prefill MoE
    uint16_t* h_prefill_cpu_out_{nullptr};    // Lazy pinned [cap_toks, 2048] FP16 partial outputs for hybrid CPU prefill MoE
    uint32_t h_prefill_cpu_cap_toks_{0};
    int32_t* h_router_ids_{nullptr};
    float* h_router_weights_{nullptr};
    int32_t* h_argmax_id_{nullptr};
    const uint8_t** h_slot_ptrs_{nullptr};
    float* h_hit_weights_{nullptr};
    float* h_mixed_{nullptr};
    float* h_cpu_moe_out_{nullptr};
    uint8_t* h_ple_fp8_{nullptr};
    uint8_t* h_promo_bounce_{nullptr};  // 1 x kExpertSlotBytes (~1.7 MiB) for async LRFU promotion

    // 8-slot race-free async LRFU background promotion ring on copy_stream_
    static constexpr uint32_t kPromoRing = 8;
    struct PromoSlot {
        void* ev_wait{nullptr};
        void* ev_done{nullptr};
        uint8_t* h_bounce{nullptr};
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
        bool active{false};
    };
    std::array<PromoSlot, kPromoRing> promo_ring_{};
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<uint8_t> miss_seen_bit_;   // 2-hit admission filter once cache is full
    std::vector<float> expert_lrfu_;       // Stage 4 C3/C4: unique-round exposed-criticality LRFU score
    std::vector<double> expert_session_hits_;  // Cumulative session hits for warm-profile learning
    double lrfu_inv_decay_{1.0};           // Stage 4 C1: O(1) lazy global decay multiplier
    uint64_t lrfu_step_counter_{0};
    uint32_t free_slot_cursor_{0};
    uint32_t rounds_since_prefill_{0};

    // Stage 4 C1: O(log N) L1-resident indexed binary min-heap over resident VRAM slots
    std::vector<uint32_t> heap_slot_;
    std::vector<int32_t> slot_heap_pos_;
    void heap_clear();
    void heap_rebuild();
    void heap_sift_up(size_t pos);
    void heap_sift_down(size_t pos);
    void heap_push(uint32_t slot);
    void heap_remove(uint32_t slot);
    void heap_update(uint32_t slot);
    int32_t heap_pop_min();
    float heap_min_score() const;
    void maybe_rescale_lrfu();

    // Stage 4 C5 + B7: Idle-DDR5 inter-round promotion burst + off-critical-path bookkeeping + 256-entry backlog
    struct PendingPromo {
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
    };
    static constexpr uint32_t kRoundLogMaxEntries = 128u;
    static constexpr uint32_t kMaxPromoBacklog = 256u;
    struct RoundLayerLog {
        uint8_t valid{0};
        uint8_t n_hits{0};
        uint8_t n_misses{0};
        uint8_t pad{0};
        float cpu_compute_ms{0.0f};
        uint8_t hit_exp[kRoundLogMaxEntries]{};
        uint8_t hit_cnt[kRoundLogMaxEntries]{};
        uint8_t miss_exp[kRoundLogMaxEntries]{};
        uint8_t miss_cnt[kRoundLogMaxEntries]{};
    };
    std::array<RoundLayerLog, Qwen4A3BShape::kNumLayers> round_layer_log_{};
    bool round_log_has_pending_{false};
    uint32_t round_bookkeep_counter_{0u};
    uint32_t pcie_base_burst_{18u};
    double gpu_base_ms_{0.025};
    double gpu_per_hit_ms_{0.0065};
    std::vector<uint32_t> slot_last_hit_round_;
    std::vector<uint32_t> promo_queue_;
    std::vector<uint32_t> promo_backlog_;
    std::vector<uint8_t> promo_queued_bit_;
    std::vector<uint32_t> expert_last_miss_step_;
    std::vector<PendingPromo> pending_round_promos_;
    std::vector<PendingPromo> in_place_round_promos_;
    bool promo_wait_recorded_{false};
    int32_t try_claim_inplace_victim(uint32_t layer_idx, float proj_score, float hyst);
    void apply_deferred_round_bookkeeping();
    void seed_promo_backlog(const std::vector<float>& prompt_hits);
    void publish_in_place_promos();
    bool drain_round_promotions(bool blocking, std::string& err);
    bool flush_round_promotions(std::string& err);
    bool flush_round_promotions_plan(std::string& err);

    // Layer-gated promotion DMA (EXTENSA_PROMO_GATE=<min copies per layer>, default 2, 0 = off): flush issues the first
    // promo_gate_head_ copies at once (they run during the draft); the rest wait in promo_deferred_ and the verify
    // issues them (at least promo_gate_k_ per layer) after each layer's MoE combine, when the CPU expert pool has
    // finished reading DRAM for that layer and the next layer's pre-MoE GPU work runs. Promotions copied at the flush are published when
    // ev_promo_batch_done_ completes, the deferred ones (pending_tail_promos_) when ev_promo_tail_done_ does.
    std::vector<PinnedArena::H2DBatchCopy> promo_batch_;     // copies planned by the flush, not yet issued
    std::vector<PinnedArena::H2DBatchCopy> promo_deferred_;  // copies waiting for a layer gate
    size_t promo_deferred_pos_{0};
    std::vector<PendingPromo> pending_tail_promos_;  // promotions whose copy is in promo_deferred_
    bool promo_batch_event_pending_{false};  // ev_promo_tail_done_ must be recorded after the last deferred copy
    void* ev_promo_tail_done_{nullptr};
    uint32_t promo_gate_k_{2u};
    uint32_t promo_gate_head_{16u};
    uint32_t promo_gate_last_layer_{31u};
    // Gate only from this context length on (EXTENSA_PROMO_GATE_MIN_CTX, default 98304; 0 = at every length).
    uint32_t promo_gate_min_ctx_{98304u};
    void* ev_promo_gate_{nullptr};
    // EXTENSA_PROMO_DUMMY=<n> (diagnostic): n extra expert copies per round into a scratch VRAM slot, issued like
    // promotions (same timing and gating); output unchanged. Measures what a promotion costs.
    uint32_t promo_dummy_n_{0u};
    uint32_t promo_dummy_seq_{0u};
    uint32_t promo_dummy_every_{1u};  // EXTENSA_PROMO_DUMMY_EVERY=<m>: dummies on every m-th flush only
    uint32_t promo_dummy_flush_{0u};
    uint8_t* d_promo_dummy_{nullptr};
    // Promotion DMA timing for EXTENSA_ROUND_TRACE (X line: x[28] span us, x[29] real, x[30] dummy copies of the
    // previous batch, x[31] deferred copies left at the flush, x[18] dummies issued at this flush).
    void* ev_promo_t0_{nullptr};
    void* ev_promo_t1_{nullptr};
    bool promo_t_pending_{false};
    uint32_t promo_t_real_{0u};
    uint32_t promo_t_dummy_{0u};
    uint64_t promo_skip_busy_{0u};  // flushes that found the previous batch still in flight
    bool promo_submit_gated(uint32_t layer_idx, bool all, std::string& err);

    // Direct-mapped in-RAM PLE row cache (default 8 MiB = 65,536 rows x 128 B, runtime power-of-2 1..256 MiB)
    PleCacheLayout ple_cache_layout_{};
    std::vector<uint64_t> ple_cache_tags_;
    std::vector<uint8_t> ple_cache_data_;
    std::vector<uint8_t> ple_mega_buf_;
    // Cross-chunk PLE prefetch (EXTENSA_PLE_PREFETCH_NEXT, default on): while chunk N runs layers 2..L, a thread
    // fetches the PLE rows of chunk N+1 (tokens set by forward_batch) so chunk N+1 does not wait on SSD reads.
    std::thread ple_pf_thread_;
    std::vector<uint64_t> ple_pf_rows_;
    std::vector<uint8_t> ple_pf_buf_;
    bool ple_pf_ok_{false};
    std::string ple_pf_err_;
    uint32_t ple_pf_n_{0};
    const int32_t* ple_next_tokens_{nullptr};
    uint32_t ple_next_count_{0};
    void ple_prefetch_join() {
        if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    }
    // Shadow-View SAM index of a long prompt, built on a thread while the prompt prefills instead of in the first
    // decode round (0.4 s at 128K, 0.9 s at 264K). Same sync_tokens calls on the same tokens, only earlier.
    // EXTENSA_SHADOW_PRESYNC=0 disables. Joined before any use of the drafter's shadow SAM and on reset.
    std::thread shadow_presync_thread_;
    void shadow_presync_start(const int32_t* token_ids, uint32_t count);
    void shadow_presync_join() {
        if (shadow_presync_thread_.joinable()) shadow_presync_thread_.join();
    }

    // Wave 2: Exact Clustered Cauchy-Schwarz lm_head index (~9 MiB VRAM, allocated before expert cache)
    ops::Q6LmHeadClusterIndex lmhead_cluster_idx_{};
    VramArena lmhead_cluster_scratch_vram_;

    // Reusable host logits buffer (only used when temperature > 0)
    std::vector<float> h_logits_;
};

}  // namespace extensa::models::qwen4_moe

// Wave 2 Blackwell prefill accelerator entrypoints (implemented in src/ops/gemm.cu & src/ops/gemv_dense_nvfp4.cu).
namespace extensa::ops {

// Toggle for T_hc=512 + full-rate QMMA.SF Basalt-style BM=128, BD=32 fused hc.up prefill
// (EXTENSA_PREFILL_HC_QMMA_SF=1 default on sm_120a, 0 on older GPUs).
bool prefill_hc_qmma_sf_enabled();

// Full-rate QMMA.SF (2.0x FP8-TC) Basalt-style BM=128, BD=32 fused hc.up + pre_gated_mix (+ optional mixed_fp8):
// Expects pre-quantized hc_lo_fp8[batch, 256] + hc_lo_scales[batch] (from silu_scale_quantize_f32_to_fp8).
bool hc_up_mix_quant_prefill_qmma_sf(const Fp8Matrix& up,
                                     const uint8_t* hc_lo_fp8_dev,
                                     const float* hc_lo_scales_dev,
                                     const uint16_t* xn_bf16_dev,
                                     float* mixed_f32_dev,
                                     uint16_t* mixed_bf16_dev,
                                     uint8_t* mixed_fp8_dev,
                                     float* mixed_scales_dev,
                                     uint16_t* tmp_mixed_bf16_dev,
                                     uint32_t batch,
                                     uint32_t hidden,
                                     uint32_t hc_count,
                                     void* stream,
                                     std::string& err,
                                     bool discard_xn_l2 = false);

// Toggle for Wave 2 Blackwell sm_120a optimized prefill MoE (1-term mxf4nvf4 exact tile table +
// ldmatrix + L2 Evict::first + redux.sync.max.abs.f32 + opaque register pin) & dense QMMA.SF GEMM
// (EXTENSA_PREFILL_MOE_OPT=1 default on sm_120a, 0 on older GPUs).
bool prefill_moe_opt_enabled();

inline uint64_t nvfp4_opt_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t c_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t r_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return c_b + s_b + r_b;
}

inline uint64_t nvfp4_opt_inter_scratch_bytes(uint32_t max_pairs,
                                              uint32_t inter_size,
                                              uint32_t max_tiles = 2048u) {
    const uint64_t c_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t b_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    const uint64_t t_b = (static_cast<uint64_t>(max_tiles) * 16ull + 256ull + 255ull) & ~255ull;
    return c_b + s_b + b_b + t_b;
}

// Compute-bound 1-term Blackwell sm_120a mxf4nvf4 grouped MoE prefill kernel:
// Exact GPU tile table (0 empty CTAs, handles ALL cnt >= 1 uniformly with 0 F16 fallback),
// ldmatrix.x4/x2, L2 Evict::first weights, redux.sync.max.abs.f32 quantization, opaque() pin,
// and coalesced float2 relaxed atomicAdd epilogue.
bool nvfp4_experts_batch_grouped_opt(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok_dev,
                                     const float* pair_w_dev,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t gate_data_off,
                                     uint64_t gate_scale_off,
                                     uint64_t up_data_off,
                                     uint64_t up_scale_off,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     void* stream,
                                     std::string& err,
                                     bool zero_out,
                                     float gate_softcap,
                                     float up_softcap,
                                     uint8_t* x_opt_scratch_dev,
                                     bool x_opt_ready,
                                     uint8_t* inter_opt_scratch_dev,
                                     uint32_t wave_total_pairs);

// Full-rate QMMA.SF (2.0x FP8-TC) dense prefill GEMM (M >= 64, long-K, zero-softmax, fused outer-vec scales):
// Y[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch].
bool gemm_fp8_qmma_sf_dense(const uint8_t* w_fp8_dev,
                            const float* w_row_scales_dev,
                            const uint8_t* x_fp8_dev,
                            const float* x_tok_scales_dev,
                            void* y_dev,
                            bool out_bf16,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols,
                            float alpha,
                            void* stream,
                            std::string& err);

// Compute-bound Blackwell sm_120a mxf4nvf4 dense NVFP4 prefill GEMM (M >= 64, K % 128 == 0, N % 64 == 0).
bool gemm_nvfp4_prefill_tc(const Nvfp4Matrix& w,
                           const float* x_f32_dev,
                           float* y_f32_dev,
                           uint32_t batch,
                           uint8_t* x_fp4_scratch_dev,
                           void* stream,
                           std::string& err);

}  // namespace extensa::ops
