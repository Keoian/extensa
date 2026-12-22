#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sched.h>
#endif

namespace extensa::ops {

struct CpuTopologyPlan {
    std::vector<uint32_t> physical_cpus;  // Preferred physical fast cores (hybrid P+E or non-hybrid 1-per-core)
    std::vector<uint32_t> all_cpus;       // physical_cpus followed by remaining logical CPUs (for explicit overrides)
    uint32_t p_core_count{0};             // Number of leading physical_cpus that are P-cores (0 on non-hybrid CPUs)
    uint32_t default_threads{1};
    uint32_t hybrid_default_active{1};    // Active worker default on hybrid Intel CPUs: P + min(4, E/2) (e.g. 6P+4E=10 on 255H)
};

// Worker wait policy configured via EXTENSA_CPU_SPIN_MODE=auto|hybrid|legacy|tpause|waitpkg|short.
// Default (unset / auto) uses Hybrid mode on WaitPkg-capable CPUs (P-core short-spin before UMWAIT/TPAUSE).
enum class CpuSpinMode : uint8_t {
    Auto = 0,
    Legacy = 1,
    Tpause = 2,
    Short = 3,
    Hybrid = 4,
};

// Load-verified 1-bit-per-tensor fast UE4M3->FP32 scale decode metadata stored in ExpertMeta::pad[0]
// (offset +24 bytes into 256-byte ExpertMetaPod). Magic-guarded so zero-initialized/unscanned slots
// cleanly take the full subnormal/zero/NaN scale decode path (100% bit-exact!).
inline constexpr uint32_t kExpertScaleFlagsMagicMask = 0xFFFFFF00u;
inline constexpr uint32_t kExpertScaleFlagsMagic     = 0x45585300u;  // "EXS\0"
inline constexpr uint32_t kExpertScaleFastGate       = 1u << 0;
inline constexpr uint32_t kExpertScaleFastUp         = 1u << 1;
inline constexpr uint32_t kExpertScaleFastDown       = 1u << 2;
inline constexpr uint32_t kExpertScaleFastAll        = kExpertScaleFastGate | kExpertScaleFastUp | kExpertScaleFastDown;
inline constexpr uint32_t kExpertScalePackedSc6      = 1u << 3;  // Scales at gate/up/down_scale_off are 6-bit SC6 packed
inline constexpr uint32_t kExpertScaleOutlierCpuOnly = 1u << 4;  // Outlier (span > 63): raw 8-bit scales at pad[2..3] ptr
inline constexpr uint32_t kExpertSc6BasesTag         = 0xC6000000u;

struct Sc6ScanResult {
    uint8_t min_val{0};
    uint8_t max_val{0};
    bool fits_sc6{false};    // (max_val - min_val) <= 63
    bool all_normal{false};  // min_val >= 0x08 && max_val <= 0x7E
};

// Scan UE4M3 scale tensor to find exact [min, max] and check SC6 (span <= 63) + normal [0x08..0x7E] eligibility.
Sc6ScanResult sc6_scan_scales(const uint8_t* scales, size_t nbytes);

// Bit-exact 6-bit offset packing: 4 scales [base..base+63] -> 3 bytes (little-endian 24-bit word).
// `n_scales` must be a multiple of 4.
void sc6_pack_scales(const uint8_t* src_u8, size_t n_scales, uint8_t base_u8, uint8_t* dst_sc6);

// Bit-exact inverse of sc6_pack_scales(): `(n_scales * 3) / 4` SC6 bytes -> `n_scales` raw UE4M3 bytes.
void sc6_unpack_scales(const uint8_t* src_sc6, size_t n_scales, uint8_t base_u8, uint8_t* dst_u8);

// Pack one expert's gate/up/down 8-bit scale tensors into SC6 inside `sc6_slot` and stamp ExpertMeta::pad[0..1].
// Returns true if all 3 tensors fit in 6-bit offset range (span <= 63).
// Returns false if any tensor exceeds span 63 (outlier: caller keeps raw 8-bit scales and calls stamp_expert_sc6_outlier).
bool pack_expert_slot_sc6(uint8_t* sc6_slot,
                          const uint8_t* gate_scales_u8,
                          uint64_t gate_scale_u8_bytes,
                          uint64_t sc6_gate_scale_off,
                          const uint8_t* up_scales_u8,
                          uint64_t up_scale_u8_bytes,
                          uint64_t sc6_up_scale_off,
                          const uint8_t* down_scales_u8,
                          uint64_t down_scale_u8_bytes,
                          uint64_t sc6_down_scale_off,
                          uint64_t sc6_meta_off);

// Stamp a rare outlier expert (span > 63) in an SC6 arena to point to its persistent contiguous raw 8-bit scale table
// `[gate_u8, up_u8, down_u8]` in host RAM (CPU-only, 100% bit-exact!).
void stamp_expert_sc6_outlier(uint8_t* sc6_slot,
                              uint64_t sc6_meta_off,
                              const uint8_t* outlier_scales_u8_contiguous,
                              uint64_t gate_scale_u8_bytes,
                              uint64_t up_scale_u8_bytes,
                              uint64_t down_scale_u8_bytes);

// Returns true iff every UE4M3 scale byte in [scales, scales + nbytes) lies strictly in [0x08..0x7E]
// (zero 0x00, zero subnormals 0x01..0x07, zero NaN 0x7F, zero >=0x80), proving the 3-instruction F16C
// decode (vpsllw 7 + vpaddw 0x2000 + vcvtph2ps) is 100% bit-exact.
bool ue4m3_scales_all_normal(const uint8_t* scales, size_t nbytes);

// Scan one expert's gate/up/down scale tensors and stamp magic-guarded flags into ExpertMeta::pad[0].
// Returns the stamped flag word.
uint32_t stamp_expert_scale_flags(uint8_t* host_slot,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off);

// Scan and stamp all experts in a writable host expert arena in parallel (~15 ms for 10,240 experts).
void stamp_all_expert_scale_flags(uint8_t* host_base,
                                  uint64_t slot_stride,
                                  uint32_t num_experts,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off,
                                  uint32_t num_threads = 0,
                                  uint32_t* out_fast_tensors = nullptr);

// Runtime CPUID Leaf 7 Subleaf 0 ECX bit 5 check for Intel WaitPkg (UMONITOR/UMWAIT/TPAUSE).
bool cpu_supports_waitpkg();

// Parse EXTENSA_CPU_SPIN_MODE env string (case-insensitive; unknown/null -> Auto).
CpuSpinMode parse_cpu_spin_mode(const char* env_val);

// Phase 12B: Low-power host polling helpers for CUDA stream/event sync (eliminates Core 0 103C
// cudaDeviceScheduleSpin burn across GPU verify/draft waits without adding syscall/futex latency).
// Enabled when WaitPkg (CPUID.07H.0:ECX[5]) is supported and EXTENSA_CPU_SPIN_MODE != legacy.
bool cpu_low_power_cuda_wait_enabled();
void cpu_low_power_cuda_wait_step(uint32_t poll_iter);

// Parse a Linux sysfs CPU list string (e.g. "0-5", "0,8", "0,2-5,8\n") into logical CPU IDs.
std::vector<uint32_t> parse_cpu_list_string(const std::string& text);

// Select one logical CPU per physical core from `candidates`, preserving candidate order
// (so P-cores remain ahead of E-cores on Intel hybrid CPUs). `siblings_by_cpu[c]` holds the
// parsed thread_siblings_list for logical CPU `c` (empty/out-of-range treats `c` as its own core).
std::vector<uint32_t> select_one_per_physical_core(const std::vector<uint32_t>& candidates,
                                                   const std::vector<std::vector<uint32_t>>& siblings_by_cpu);

// Build worker pinning order and default thread count from CPU topology inputs.
CpuTopologyPlan build_cpu_topology_plan(uint32_t hw,
                                        const std::vector<uint32_t>& p_cores,
                                        const std::vector<uint32_t>& e_cores,
                                        const std::vector<std::vector<uint32_t>>& siblings_by_cpu);

// Discover live host CPU topology via Linux sysfs.
CpuTopologyPlan discover_cpu_topology();

struct CpuStageProfile {
    uint64_t calls{0};
    double x_quant_ms{0.0};
    double stage5_ms{0.0};
    double inter_quant_ms{0.0};
    double stage6_ms{0.0};
};

// High-throughput multi-threaded AVX2/FMA CPU NVFP4 routed expert engine.
// Runs cold VRAM-missed experts directly out of DDR5 host RAM in parallel with GPU VRAM hits,
// returning only an 8 KB FP32 partial output vector instead of transferring 1.7 MB/expert over PCIe.
class CpuNvfp4Pool {
public:
    CpuNvfp4Pool() = default;
    ~CpuNvfp4Pool();

    CpuNvfp4Pool(const CpuNvfp4Pool&) = delete;
    CpuNvfp4Pool& operator=(const CpuNvfp4Pool&) = delete;

    // num_threads == 0 selects the discovered physical-core default (hybrid P+E or non-hybrid 1-per-core).
    void init(uint32_t num_threads = 0);
    void shutdown();

    // Compute weighted sum of `num_experts` NVFP4 experts on CPU:
    //   out_f32[r] = sum_{k=0..num_experts-1} weights[k] * (down_k[r] @ (silu(gate_k @ x) * (up_k @ x)))
    // Uses exact E2M1 x 2 int8 table + q8_16 activations (lossless per empirical KLD benchmarks).
    void run_experts(const uint8_t* const* host_slots,
                     const float* weights,
                     uint32_t num_experts,
                     const float* x_f32,
                     float* out_f32,
                     uint32_t hidden_size,
                     uint32_t inter_size,
                     uint64_t gate_data_off,
                     uint64_t gate_scale_off,
                     uint64_t up_data_off,
                     uint64_t up_scale_off,
                     uint64_t down_data_off,
                     uint64_t down_scale_off,
                     uint64_t meta_off,
                     float gate_softcap = 0.0f,
                     float up_softcap = 0.0f);

    // Grouped batched execution for prefill: loads ONE expert's weights ONCE from DDR5 RAM
    // and accumulates weighted outputs for all `n_tok` tokens routed to that expert!
    void run_single_expert_batched(const uint8_t* host_slot,
                                   const float* const* x_ptrs,
                                   const float* weights,
                                   float* const* out_ptrs,
                                   uint32_t n_tok,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t gate_data_off,
                                   uint64_t gate_scale_off,
                                   uint64_t up_data_off,
                                   uint64_t up_scale_off,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off,
                                   float gate_softcap = 0.0f,
                                   float up_softcap = 0.0f);

    // Single-barrier grouped layer misses for prefill (B<=32) & DFlash2 verification (B<=8):
    // Quantizes x_batch[batch, hidden] ONCE, runs ALL unique missed experts in just 2 barriers total,
    // unpacking each NVFP4 weight row ONCE across all tokens routed to that expert!
    void run_grouped_misses(const uint8_t* const* unique_slots,
                            const uint32_t* unique_off,
                            const uint32_t* unique_cnt,
                            uint32_t num_unique,
                            const uint32_t* pair_tok,
                            const float* pair_w,
                            const float* x_batch,
                            float* out_batch,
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
                            CpuStageProfile* prof = nullptr,
                            float gate_softcap = 0.0f,
                            float up_softcap = 0.0f);

    // B7 pre-quantized Q8_16 + FP16 return grouped decode misses:
    // Consumes GPU-quantized interleaved Q8_16 activations directly (skipping CPU x_quant & xq_done_ barrier!)
    // and optionally writes FP16 partial outputs into `out_batch_f16` (2x smaller H2D!).
    // `out_batch_f32` is used as per-thread L1-hot FP32 accumulator scratch (must be [batch, hidden_size]).
    void run_grouped_misses_q8_f16(const uint8_t* const* unique_slots,
                                   const uint32_t* unique_off,
                                   const uint32_t* unique_cnt,
                                   uint32_t num_unique,
                                   const uint32_t* pair_tok,
                                   const float* pair_w,
                                   const int8_t* x_q8_even,
                                   const int8_t* x_q8_odd,
                                   const int32_t* x_bias12,
                                   const float* x_scales,
                                   float* out_batch_f32,
                                   uint16_t* out_batch_f16,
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
                                   CpuStageProfile* prof = nullptr,
                                   float gate_softcap = 0.0f,
                                   float up_softcap = 0.0f);

    // Large-batch grouped layer misses for hybrid CPU+GPU prefill (arbitrary batch & cnt, e.g. B up to 16384):
    // Lazily sizes dynamic quantization buffers (0 overhead during decode), pre-unpacks NVFP4 weight rows once
    // across multi-token tiles, and writes deterministic FP32 partial outputs to `out_batch[batch, hidden_size]`.
    void run_prefill_misses(const uint8_t* const* unique_slots,
                            const uint32_t* unique_off,
                            const uint32_t* unique_cnt,
                            uint32_t num_unique,
                            const uint32_t* pair_tok,
                            const float* pair_w,
                            uint32_t total_pairs,
                            const float* x_batch,
                            float* out_batch,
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
                            CpuStageProfile* prof = nullptr,
                            float gate_softcap = 0.0f,
                            float up_softcap = 0.0f);

    // Compact-bandwidth hybrid prefill variant: reads BF16 activations (already produced on GPU for router/shared)
    // and writes FP16 partial outputs (halves PCIe D2H+H2D activation traffic and pinned host staging RAM!).
    void run_prefill_misses_bf16_f16(const uint8_t* const* unique_slots,
                                     const uint32_t* unique_off,
                                     const uint32_t* unique_cnt,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok,
                                     const float* pair_w,
                                     uint32_t total_pairs,
                                     const uint16_t* x_batch_bf16,
                                     uint16_t* out_batch_f16,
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
                                     CpuStageProfile* prof = nullptr,
                                     float gate_softcap = 0.0f,
                                     float up_softcap = 0.0f);

    // Asynchronous variant of run_grouped_misses_q8_f16 (EXTENSA_CPU_ASYNC, default on in the engine): when eligible
    // (robust dispatch, <= kMaxPipelinedExperts experts, <= 512 pairs, > 1 thread) the workers start the job and the
    // call returns at once with true; the thread that completes the last output row stores `done_seq` to
    // `*done_flag` (read by a GPU wait kernel on mapped memory). The caller joins later through finish_async().
    // Arithmetic and per-element work split are those of the synchronous call, so outputs are bit-identical.
    // Returns false (nothing started) when not eligible; the caller then uses the synchronous call.
    bool start_grouped_misses_q8_f16_async(const uint8_t* const* unique_slots,
                                           const uint32_t* unique_off,
                                           const uint32_t* unique_cnt,
                                           uint32_t num_unique,
                                           const uint32_t* pair_tok,
                                           const float* pair_w,
                                           const int8_t* x_q8_even,
                                           const int8_t* x_q8_odd,
                                           const int32_t* x_bias12,
                                           const float* x_scales,
                                           float* out_batch_f32,
                                           uint16_t* out_batch_f16,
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
                                           volatile uint32_t* done_flag,
                                           uint32_t done_seq);
    // Joins a pending asynchronous job (the calling thread takes any unclaimed range), waits for the workers that
    // joined it and returns its compute time in ms (dispatch -> last output row); 0 if none was pending.
    double finish_async();
    bool async_pending() const { return async_pending_; }

    uint32_t num_threads() const { return num_threads_; }
    uint32_t active_threads() const { return active_threads_; }
    uint32_t pcore_spin_us() const { return pcore_spin_us_; }
    CpuSpinMode spin_mode() const { return spin_mode_; }
    bool moe_v2_enabled() const { return moe_v2_; }
    bool fast_scales_enabled() const { return fast_scales_; }
    bool hybrid_auto_enabled() const { return hybrid_auto_eligible_; }
    bool micro_v3_enabled() const { return micro_v3_; }
    bool k43_micro_enabled() const { return k43_micro_; }

private:
    struct Job {
        const uint8_t* const* host_slots{nullptr};
        const float* weights{nullptr};
        const float* x_batch_f32{nullptr};
        const uint16_t* x_batch_bf16{nullptr};
        const int8_t* x_q8_even{nullptr};
        const int8_t* x_q8_odd{nullptr};
        const int32_t* x_bias12{nullptr};
        const float* x_scales{nullptr};
        float* out_f32{nullptr};
        uint16_t* out_f16{nullptr};
        const uint8_t* single_slot{nullptr};
        float* const* batch_out_ptrs{nullptr};
        const uint32_t* unique_off{nullptr};
        const uint32_t* unique_cnt{nullptr};
        const uint32_t* pair_tok{nullptr};
        const float* pair_w{nullptr};
        uint32_t batch_toks{0};
        uint32_t num_experts{0};
        uint32_t hidden_size{0};
        uint32_t inter_size{0};
        uint32_t active_threads{1};
        uint64_t gate_data_off{0};
        uint64_t gate_scale_off{0};
        uint64_t up_data_off{0};
        uint64_t up_scale_off{0};
        uint64_t down_data_off{0};
        uint64_t down_scale_off{0};
        uint64_t meta_off{0};
        float gate_softcap{0.0f};
        float up_softcap{0.0f};
        volatile uint32_t* done_flag{nullptr};  // async stage 58: the last completed output row stores done_seq here
        uint32_t done_seq{0};
        int stage{0};  // 1=decode g+u, 2=decode down, 3=single g+u, 4=single down, 56=grouped v1, 57=prefill, 58=grouped v2
    };

    void worker_loop(uint32_t tid);
    void run_stage_slice(uint32_t tid, const Job& job);
    void dispatch_stage(int stage, uint32_t active_t = 0u);
    bool dispatch_begin(int stage, uint32_t eff_t);           // set up + wake workers; returns robust
    void dispatch_end(int stage, uint32_t eff_t, bool robust);  // caller slice, close epoch, wait for joined workers
    bool try_join_epoch(uint64_t ep);
    static constexpr uint64_t kJoinClosed = 1ull << 31;
    static constexpr uint64_t kJoinRobust = 1ull << 30;
    static constexpr uint64_t kJoinCountMask = (1ull << 30) - 1ull;
    void plan_v2_partitions(uint32_t num_unique, uint32_t hidden_size, uint32_t inter_size, uint32_t active_t);
    uint32_t select_hybrid_active_threads(uint32_t num_unique, bool& out_measure);
    void record_hybrid_probe_sample(uint32_t used_threads, double dt_ms, double bytes_gb);

    uint32_t num_threads_{0};
    uint32_t active_threads_{0};
    uint32_t last_dispatched_active_{0};
    uint32_t num_pcores_{0};
    uint32_t pcore_spin_us_{35};
    CpuSpinMode spin_mode_{CpuSpinMode::Auto};
    bool use_waitpkg_{false};
    bool use_hybrid_spin_{false};
    bool moe_v2_{true};
    bool fast_scales_{true};
    bool micro_v3_{true};
    bool k43_micro_{true};
    bool explicit_threads_{false};
    bool hybrid_auto_eligible_{false};
    uint32_t hybrid_low_threads_{0};
    uint32_t hybrid_high_threads_{0};
    uint32_t hybrid_chosen_threads_{0};
    uint32_t hybrid_probe_phase_{0};  // 0=warmup, 1=probing, 2=steady
    uint32_t hybrid_probe_step_{0};
    double hybrid_low_ms_{0.0};
    double hybrid_low_gb_{0.0};
    double hybrid_high_ms_{0.0};
    double hybrid_high_gb_{0.0};
    uint64_t tsc_per_us_{3000};
    std::vector<uint32_t> worker_cpus_;
    std::vector<uint32_t> s5_start_;
    std::vector<uint32_t> s5_end_;
    std::vector<uint32_t> s6_start_;
    std::vector<uint32_t> s6_end_;
    uint32_t s5_dyn_start_{0};
    uint32_t s6_dyn_start_{0};
    uint32_t active_toks_[64]{};
    uint32_t n_active_toks_{0};
    bool use_pipelined_s56_{false};
    static constexpr uint32_t kMaxPipelinedExperts = 32u;
    struct alignas(64) PaddedAtomicU32 {
        std::atomic<uint32_t> val{0};
    };
    PaddedAtomicU32 exp_s5_done_[kMaxPipelinedExperts]{};
    static constexpr uint32_t kMaxClaimThreads = 64u;
    PaddedAtomicU32 s5_claim_[kMaxClaimThreads]{};
    PaddedAtomicU32 s6_claim_[kMaxClaimThreads]{};
    std::vector<std::thread> workers_;
    std::thread::id init_thread_id_{};
#ifndef _WIN32
    cpu_set_t saved_caller_affinity_{};
#else
    uintptr_t saved_win_affinity_{0};
#endif
    bool has_saved_affinity_{false};

    // Stage 5A: Pad all hot atomics to separate 64B cache lines (zero cross-core false sharing!)
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint32_t> done_count_{0};
    alignas(64) std::atomic<uint32_t> sleeping_{0};
    alignas(64) std::atomic<uint32_t> active_threads_atomic_{0};
    alignas(64) std::atomic<uint32_t> next_work_{0};
    alignas(64) std::atomic<uint32_t> next_xq_{0};
    alignas(64) std::atomic<uint32_t> xq_done_{0};
    alignas(64) std::atomic<uint32_t> phase5_done_{0};
    alignas(64) std::atomic<uint32_t> next_work6_{0};
    // Robust dispatch (EXTENSA_CPU_POOL_ROBUST, default 1): stage 58 work is all dynamic and a worker must join the
    // current epoch before it takes work; the caller waits only for workers that joined, so a worker the OS has
    // descheduled no longer stalls the call. 2 = alternate per call (diagnostics). high 32 bits = epoch, bit 31 = closed.
    alignas(64) std::atomic<uint64_t> join_state_{0};
    uint32_t robust_mode_{1u};
    uint64_t robust_calls_{0};
    bool cur_robust_{false};
    // Async stage 58 (start_grouped_misses_q8_f16_async / finish_async); job arrays are copied here because the
    // caller's buffers go out of scope before the job ends.
    alignas(64) std::atomic<uint32_t> s6_rows_done_{0};
    alignas(64) std::atomic<uint64_t> async_t1_tsc_{0};
    uint64_t async_t0_tsc_{0};
    uint32_t async_eff_t_{0};
    bool async_pending_{false};
    const uint8_t* async_slots_[kMaxPipelinedExperts]{};
    uint32_t async_off_[kMaxPipelinedExperts]{};
    uint32_t async_cnt_[kMaxPipelinedExperts]{};
    uint32_t async_tok_[512]{};
    float async_w_[512]{};
    std::mutex cv_mu_;
    std::condition_variable cv_;

    Job cur_job_{};

    // Quantized activation buffers (pre-split even/odd nibbles per 16-element group for zero-shuffle AVX-VNNI)
    static constexpr uint32_t kMaxGroups = 256;  // up to 4096 hidden
    static constexpr uint32_t kMaxExperts = 8;
    static constexpr uint32_t kMaxBatchTok = 64;
    static constexpr uint32_t kMaxGroupedPairs = 512;
    alignas(64) int8_t x_q8_even_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) int8_t x_q8_odd_[kMaxBatchTok * kMaxGroups * 8]{};
    alignas(64) int32_t x_bias12_[kMaxBatchTok * kMaxGroups]{};
    alignas(64) float x_scales_[kMaxBatchTok * kMaxGroups]{};

    std::vector<float> inter_f32_;
    std::vector<int8_t> inter_q8_even_;
    std::vector<int8_t> inter_q8_odd_;
    std::vector<int32_t> inter_bias12_;
    std::vector<float> inter_scales_;

    // Lazy large-batch buffers for run_prefill_misses (0 bytes allocated during decode)
    std::vector<int8_t> pf_x_q8_even_;
    std::vector<int8_t> pf_x_q8_odd_;
    std::vector<int32_t> pf_x_bias12_;
    std::vector<float> pf_x_scales_;
    std::vector<int8_t> pf_inter_q8_even_;
    std::vector<int8_t> pf_inter_q8_odd_;
    std::vector<int32_t> pf_inter_bias12_;
    std::vector<float> pf_inter_scales_;
};

// CPU reference interleaved Q8_16 quantizer (exposed for GPU/CPU Q8_16 parity unit tests).
void quantize_split_q8_16_interleaved_ref(const float* x,
                                          uint32_t n,
                                          int8_t* q_even,
                                          int8_t* q_odd,
                                          int32_t* bias12,
                                          float* scales);

}  // namespace extensa::ops
