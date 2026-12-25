#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa {

struct DeviceInfo {
    int device_id{0};
    std::string name;
    int cc_major{0};
    int cc_minor{0};
    int sm_count{0};
    uint64_t vram_total_bytes{0};
    uint64_t vram_free_bytes{0};
    uint64_t l2_cache_bytes{0};
    uint64_t max_persisting_l2_bytes{0};
    int pcie_gen{0};
    int pcie_width{0};
};

bool query_device_info(int device_id, DeviceInfo& out, std::string& err);
bool query_vram_usage(uint64_t& free_bytes, uint64_t& total_bytes, std::string& err);

inline constexpr uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + (a - 1)) & ~(a - 1);
}

// Monotonic 256-byte-aligned VRAM bump arena (owns one cudaMalloc slab).
class VramArena {
public:
    VramArena() = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    bool init(uint64_t capacity_bytes, std::string& err);
    void release();

    void* alloc(uint64_t bytes, uint64_t alignment = 256);
    void reset() { used_ = 0; }

    uint8_t* base() const { return base_; }
    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t remaining() const { return capacity_ - used_; }

private:
    uint8_t* base_{nullptr};
    uint64_t capacity_{0};
    uint64_t used_{0};
};

// madvise() hint for a file-backed PinnedArena (MADV_NORMAL / MADV_RANDOM / MADV_SEQUENTIAL).
enum class MapAdvice : uint8_t {
    Normal = 0,
    Random = 1,
    Sequential = 2,
};

// Planning result for zero-cliff partial 2 MiB THP pinning.
struct PartialPinPlan {
    uint64_t total_bytes{0};
    uint64_t target_pin_bytes{0};
    uint64_t slab_bytes{0};
    uint32_t num_slabs{0};
};

// Compute how many contiguous 2 MiB THP slabs (of `slab_bytes`, default 512 MiB) can be safely
// pinned via cudaHostRegister while leaving at least `ram_headroom_bytes` for the OS.
PartialPinPlan compute_partial_pin_plan(uint64_t capacity_bytes,
                                        uint64_t mem_avail_bytes,
                                        uint64_t ram_headroom_bytes,
                                        uint64_t slab_bytes = (512ull << 20),
                                        uint64_t max_pin_bytes = UINT64_MAX);

// Host RAM arena for offloaded experts:
// Uses 2 MiB THP-backed page-locked RAM when MemAvailable comfortably exceeds capacity + headroom,
// pins as many contiguous 2 MiB THP slabs as safely fit under RAM pressure (zero-cliff partial pin),
// and gracefully falls back to 2 MiB-aligned pageable THP RAM when RAM is severely tight.
class PinnedArena {
public:
    PinnedArena() = default;
    ~PinnedArena();

    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;

    bool init(uint64_t capacity_bytes,
              bool gpu_mapped,
              std::string& err,
              uint64_t ram_headroom_bytes = (2560ull << 20),
              uint64_t max_pin_bytes = UINT64_MAX,
              uint64_t slab_bytes = (512ull << 20));
    // Two-phase THP host allocation for overlapped cold startup:
    // 1. reserve_thp_host(): pure CPU/OS 2 MiB THP virtual allocation (0 CUDA calls, can run while GPU wakes from D3cold).
    // 2. finalize_thp_pin(): pins the populated THP arena via cudaHostRegister once CUDA is ready (skips redundant zero-fault).
    bool reserve_thp_host(uint64_t capacity_bytes, std::string& err);
    bool finalize_thp_pin(bool gpu_mapped,
                          std::string& err,
                          uint64_t ram_headroom_bytes = (2560ull << 20),
                          uint64_t max_pin_bytes = UINT64_MAX,
                          uint64_t slab_bytes = (512ull << 20),
                          bool already_populated = true);
    // Opt-in `--expert-store mmap`: read-only MAP_SHARED view of `capacity_bytes` at page-aligned `file_offset`
    // in a prebuilt expert store file. Never pinned or GPU-mapped: the page cache backs it instead of RAM + swap.
    // `advice` applies to the whole mapping. POSIX only: returns false with `err` set on Windows.
    bool init_file_backed(const std::string& path, uint64_t file_offset, uint64_t capacity_bytes, MapAdvice advice,
                          std::string& err);
    // File-backed only (no-op otherwise): start async readahead of [offset, offset + bytes) with MADV_WILLNEED,
    // for bulk reads (warm-cache hydration, prefill waves) and per-layer decode/prefill miss prefetching.
    void advise_willneed(uint64_t offset, uint64_t bytes) const;
    // File-backed only (no-op otherwise): check page-cache residency via mincore() and only issue MADV_WILLNEED
    // when pages are cold (avoids redundant page-table walks on page-cache-hot misses).
    void advise_willneed_if_cold(uint64_t offset, uint64_t bytes) const;
    // File-backed only (no-op otherwise): drop OS page-cache & PTE residency for [offset, offset + bytes)
    // once experts are resident in VRAM (frees ~5.45 GiB duplicate OS page cache on 16 GB laptops).
    void advise_dontneed(uint64_t offset, uint64_t bytes) const;
    // File-backed only (returns true on RAM-backed arenas): true when all pages in [offset, offset + bytes)
    // are currently resident in OS RAM (checked via mincore on Linux).
    bool is_range_resident(uint64_t offset, uint64_t bytes) const;
    // RAM-backed only (no-op on file-backed/Windows): apply MADV_HUGEPAGE (enable=true) or MADV_NOHUGEPAGE
    // (enable=false) across the host arena to cut 4 KB TLB misses on multi-GB CPU MoE expert arenas.
    bool apply_cpu_thp(bool enable) const;
    void release();

    // Dynamic pinning (Windows): unregister the highest registered slab so the pinned range stays a prefix
    // [0, pinned_bytes_). The memory stays allocated and valid; the range becomes pageable (copy_h2d_async already
    // handles that). Caller must have synchronized every stream that may DMA from the slab. Returns false when no
    // registered slab is left (or the arena is not slab-registered). repin_released_slabs() re-registers released slabs
    // lowest-offset first and stops at the first refusal; returns the number re-registered.
    bool unpin_last_slab();
    uint32_t repin_released_slabs();
    uint32_t released_slab_count() const { return static_cast<uint32_t>(released_slabs_.size()); }
    // Opt-in (Windows, EXTENSA_LOCK_TAIL=1): keep the pageable tail [pinned_bytes_, capacity_) in the working set.
    // Raises the process minimum working set by the tail size (SetProcessWorkingSetSizeEx, soft limits, maximum kept
    // above the current working set: a lower maximum makes Windows trim the whole process at once) and VirtualLocks
    // it, so the memory manager cannot trim CPU-expert / bounce-promotion pages under RAM pressure. Skipped when the
    // tail is larger than EXTENSA_LOCK_TAIL_MAX_MIB (default 4096). Returns the locked bytes (0 when off, skipped or
    // refused: the tail then stays pageable as before); `msg` describes the outcome for the startup log.
    // unpin_last_slab() extends the lock to a released slab and repin_released_slabs() unlocks a slab before
    // re-registering it. (VirtualLock of the cudaHostRegister'd prefix is refused on WDDM: error 1450.)
    uint64_t lock_pageable_tail(std::string& msg);
    uint64_t locked_bytes() const { return locked_bytes_; }
    // Diagnostic (Windows, EXTENSA_TAIL_TRACE): resident 4 KiB pages of the pageable tail [pinned_bytes_, capacity_)
    // via QueryWorkingSetEx. Returns -1 when unsupported or fully pinned; *total_pages gets the tail size in pages.
    int64_t tail_resident_pages(uint64_t* total_pages) const;

    uint8_t* host_base() const { return host_base_; }
    uint8_t* dev_base() const { return dev_base_; }
    uint64_t capacity() const { return capacity_; }
    bool is_pinned() const { return pinned_; }
    bool is_partially_pinned() const { return !pinned_ && pinned_bytes_ > 0; }
    bool is_thp_registered() const { return registered_; }
    bool is_file_backed() const { return file_backed_; }
    uint64_t pinned_bytes() const { return pinned_bytes_; }
    uint32_t pinned_slab_count() const { return static_cast<uint32_t>(registered_slabs_.size()); }
    // True iff [offset, offset + bytes) lies entirely within a single pinned registration/slab
    // (safe for raw cudaMemcpyAsync without cross-registration boundary issues).
    bool is_range_pinned(uint64_t offset, uint64_t bytes) const;
    // True iff [offset, offset + bytes) lies entirely within the pinned prefix [0, pinned_bytes_)
    // (safe for zero-bounce async DMA via copy_h2d_async, which splits at slab boundaries).
    bool is_range_fully_pinned(uint64_t offset, uint64_t bytes) const;
    // Slab-boundary-safe H2D helpers: automatically split copies at registered_slabs_ and pinned_bytes_
    // boundaries so CUDA never sees a single cudaMemcpy/cudaMemcpyAsync spanning two registrations
    // or registered+pageable memory.
    bool copy_h2d(void* dst_dev, uint64_t offset, uint64_t bytes, std::string& err) const;
    bool copy_h2d_async(void* dst_dev, uint64_t offset, uint64_t bytes, void* stream, std::string& err) const;

    // Batched slab-boundary-safe H2D helper: submits a group of independent pinned host-to-device
    // copies in a single cudaMemcpyBatchAsync call on CUDA 13.0+ (with PreferOverlapWithCompute hint
    // on CUDA 13.4+), safely falling back to individual copy_h2d_async calls on CUDA 12.x, Windows,
    // unpinned ranges, single-item batches, or when EXTENSA_DMA_BATCH=0.
    struct H2DBatchCopy {
        void* dst_dev{nullptr};
        uint64_t offset{0};
        uint64_t bytes{0};
    };
    bool copy_h2d_batch_async(const H2DBatchCopy* copies, size_t count, void* stream, std::string& err) const;

private:
    struct RegisteredSlab {
        uint64_t offset{0};
        uint64_t bytes{0};
    };

    uint8_t* host_base_{nullptr};
    uint8_t* dev_base_{nullptr};
    uint64_t capacity_{0};
    uint64_t pinned_bytes_{0};
    uint64_t slab_bytes_{0};
    uint64_t pre_fault_mem_avail_{0};
    uint64_t locked_off_{0};  // VirtualLock'd tail [locked_off_, capacity_) (Windows, EXTENSA_LOCK_TAIL=1)
    uint64_t locked_bytes_{0};
    int lock_fail_stage_{0};  // 1 = working-set quota refused, 2 = VirtualLock refused
    bool lock_range(uint64_t offset, uint64_t bytes);
    void unlock_range(uint64_t offset, uint64_t bytes);
    std::vector<RegisteredSlab> registered_slabs_;
    std::vector<RegisteredSlab> released_slabs_;  // LIFO: back() is the lowest-offset released slab
    bool slab_mapped_{false};                     // single-registration path used cudaHostRegisterMapped
    bool pinned_{false};
    bool registered_{false};
    bool file_backed_{false};
#ifndef _WIN32
    int file_fd_{-1};
    uint64_t file_offset_{0};
#endif
};

struct HostMemInfo {
    uint64_t total_bytes{0};
    uint64_t available_bytes{0};
    uint64_t swap_free_bytes{0};
};

HostMemInfo query_host_mem_info();
uint64_t query_host_mem_available();

// Simple synchronous & stream-async CUDA helpers for loader, runtime & tests.
bool cuda_copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes, std::string& err);
bool cuda_copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes, std::string& err);
bool cuda_copy_h2d_async(void* dst_dev, const void* src_host, uint64_t bytes, void* stream, std::string& err);
bool cuda_copy_d2h_async(void* dst_host, const void* src_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_copy_d2d_async(void* dst_dev, const void* src_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_malloc_dev(void** out_dev, uint64_t bytes, std::string& err);  // EXTENSA_CPU_CHECK scratch
bool cuda_memset_zero(void* dst_dev, uint64_t bytes, std::string& err);
bool cuda_memset_zero_async(void* dst_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_sync(std::string& err);
bool cuda_stream_create(void*& out_stream, std::string& err);
void cuda_stream_destroy(void* stream);
bool cuda_stream_sync(void* stream, std::string& err);
bool cuda_alloc_pinned_small(void*& out_host, uint64_t bytes, std::string& err);
bool cuda_alloc_pinned_mapped(void*& out_host, void*& out_dev, uint64_t bytes, std::string& err);
void cuda_free_pinned_small(void* host_ptr);
// Device address of pinned host memory (UVA mapping); false (and out_dev = nullptr) when the device cannot map it.
bool cuda_host_device_pointer(void* host_ptr, void*& out_dev);
bool cuda_event_create(void*& out_event, std::string& err);
bool cuda_event_create_disable_timing(void*& out_event, std::string& err);
void cuda_event_destroy(void* event);
bool cuda_event_record(void* event, void* stream, std::string& err);
bool cuda_event_record_external(void* event, void* stream, std::string& err);
// Plain (internal in a capture) record, regardless of cuda_capture_external_events().
bool cuda_event_record_internal(void* event, void* stream, std::string& err);
// While on, cuda_event_record() records external event nodes in an active stream capture (EXTENSA_LAYER_GRAPH).
void cuda_capture_external_events(bool on);
bool cuda_event_sync(void* event, std::string& err);
bool cuda_event_query_ready(void* event);
// cudaStreamQuery: true when all work is done. On WDDM it also submits the queued launches to the GPU.
bool cuda_stream_query_ready(void* stream);
float cuda_event_elapsed_ms(void* start_ev, void* end_ev);
bool cuda_stream_wait_event(void* stream, void* event, std::string& err);
bool cuda_stream_begin_capture(void* stream, std::string& err);
bool cuda_stream_end_capture_instantiate(void* stream, void*& out_graph_exec, std::string& err);
bool cuda_graph_conditionals_supported();
bool cuda_graph_create(void*& out_graph, std::string& err);
void cuda_graph_destroy(void* graph);
bool cuda_graph_instantiate(void* graph, void*& out_graph_exec, std::string& err);
bool cuda_stream_begin_capture_to_graph(void* stream, void* graph, std::string& err);
bool cuda_stream_end_capture_to_graph(void* stream, std::string& err);
bool cuda_graph_add_if_node(void* graph,
                            const uint32_t* flag_u32_dev,
                            bool want_else,
                            void*& out_if_graph,
                            void*& out_else_graph,
                            std::string& err);
bool cuda_stream_end_capture_graph(void* stream, void*& out_graph, std::string& err);
// cudaGraphExecUpdate: true when graph_exec now runs graph's nodes and parameters (false: topology refused, exec kept).
bool cuda_graph_exec_update(void* graph_exec, void* graph);
size_t cuda_graph_node_count(void* graph);
bool cuda_graph_launch(void* graph_exec, void* stream, std::string& err);
void cuda_graph_exec_destroy(void* graph_exec);
bool cuda_get_device(int& out_device, std::string& err);
bool cuda_set_device(int device, std::string& err);
void cuda_device_reset();
// Sticky fatal CUDA error state (true = healthy; false = unrecoverable device/context error).
bool cuda_is_healthy();
std::string cuda_fatal_error_message();

// Programmatic Dependent Launch (PDL) runtime guard for Hopper/Blackwell (cc >= 9.0, CUDA 12.x/13.x).
// Controlled by EXTENSA_PDL=1/0 (default 1 on cc >= 9.0) or pdl_set_override(<0=env/default, 0=off, >0=on).
bool pdl_supported();
bool pdl_enabled();
void pdl_set_override(int mode);

// Transparent Hugepages (MADV_HUGEPAGE) runtime guard for CPU MoE expert arenas.
// Controlled by EXTENSA_CPU_THP=1/0 (default 1) or cpu_thp_set_override(<0=env/default, 0=off, >0=on).
bool cpu_thp_enabled();
void cpu_thp_set_override(int mode);

// L2 cache persistence pinning (cudaAccessPolicyWindow) for Blackwell 32 MB L2 (and Ampere/Ada/Hopper).
// Controlled by EXTENSA_L2_PIN=1/0 (default 1 on cc >= 10 / sm_120a) and EXTENSA_L2_PIN_MB (default 10 MiB).
bool l2_pin_supported();
bool l2_pin_enabled();
void l2_pin_set_override(int mode);
uint64_t l2_pin_requested_bytes();
bool cuda_set_persisting_l2_size(uint64_t requested_bytes, uint64_t* out_actual_bytes, std::string& err);
bool set_stream_l2_persist_window(void* stream, const void* base_ptr, uint64_t bytes, float hit_ratio, std::string& err);
bool reset_stream_l2_persist_window(void* stream, std::string& err);
bool cuda_reset_persisting_l2_cache(std::string& err);

}  // namespace extensa
