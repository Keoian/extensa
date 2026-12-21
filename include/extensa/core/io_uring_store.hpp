#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
struct io_uring;
#endif

namespace extensa {

struct IoReadReq {
    uint32_t file_index{0};
    uint64_t file_offset{0};
    uint32_t nbytes{0};
    void* dst{nullptr};
};

// High-throughput asynchronous SSD reader built on Linux io_uring or Windows IOCP.
// Supports unbuffered direct I/O (O_DIRECT on Linux, FILE_FLAG_NO_BUFFERING on Windows)
// via pre-allocated 4 KiB-aligned bounce slabs, or buffered async reads.
class IoUringStore {
public:
    IoUringStore();
    ~IoUringStore();

    IoUringStore(const IoUringStore&) = delete;
    IoUringStore& operator=(const IoUringStore&) = delete;

    bool init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io, std::string& err);
    void close();

    // Submit a batch of asynchronous reads (non-blocking) and wait for completion with bounded timeout.
    // On io_uring CQE timeout (-ETIME), tears down the stalled ring and completes remaining requests via pread().
    bool read_batch(const IoReadReq* reqs, size_t count, std::string& err);

    static constexpr uint32_t kDefaultTimeoutMs = 10000u;
    void set_timeout_ms(uint32_t timeout_ms) { timeout_ms_ = timeout_ms; }
    uint32_t timeout_ms() const { return timeout_ms_; }
    bool used_pread_fallback() const { return fallback_to_pread_; }
    uint64_t pread_fallback_events() const { return pread_fallback_events_; }

    bool direct_io() const { return direct_io_; }
#ifdef _WIN32
    size_t file_count() const { return handles_.size(); }
#else
    size_t file_count() const { return fds_.size(); }
#endif

private:
    static constexpr size_t kBlockAlign = 4096;
    static constexpr size_t kMaxBounceBytes = 16384;  // Fits any unaligned read up to 12 KiB

    bool pread_one(const IoReadReq& r, std::string& err) const;
    bool read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const;

#ifdef _WIN32
    // Large batches (>= kLaneMinReqs) are split over EXTENSA_IO_LANES threads, each with its own handles, IOCP and
    // bounce slots, and keep a sliding window of EXTENSA_IO_LANE_QD reads in flight (no per-128 barrier).
    struct WinLane;
    static constexpr size_t kLaneMinReqs = 512;
    bool ensure_lanes(uint32_t n, uint32_t qd, std::string& err);
    int lane_read(WinLane& lane, const IoReadReq* reqs, size_t count, std::string& err) const;
    bool read_batch_lanes(const IoReadReq* reqs, size_t count, uint32_t n_lanes, std::string& err);

    void* iocp_{nullptr};
    std::vector<void*> handles_;
    std::vector<std::string> paths_;
    std::vector<std::unique_ptr<WinLane>> lanes_;
    bool lanes_broken_{false};
#else
    struct Pending {
        size_t req_idx{0};
        size_t head_skip{0};
        uint32_t expected_read{0};
        uint8_t* bounce_ptr{nullptr};
    };

    struct MtPool;
    bool ensure_mt_pool(std::string& err);
    bool read_batch_mt(const IoReadReq* reqs, size_t count, std::string& err);

    io_uring* ring_{nullptr};
    std::vector<int> fds_;
    std::vector<Pending> pending_;
    std::unique_ptr<MtPool> mt_pool_;
#endif
    std::vector<uint8_t> completed_;
    uint32_t queue_depth_{0};
    uint32_t timeout_ms_{kDefaultTimeoutMs};
    bool direct_io_{false};
    bool fallback_to_pread_{false};
    uint64_t pread_fallback_events_{0};
    uint8_t* bounce_pool_{nullptr};
    size_t bounce_pool_bytes_{0};
};

}  // namespace extensa
