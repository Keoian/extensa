#include "extensa/core/io_uring_store.hpp"

#include "extensa/core/assert.hpp"

#ifdef _WIN32

#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace extensa {

namespace {

struct OverlappedSlot {
    OVERLAPPED ov{};
    size_t req_idx{0};
    size_t head_skip{0};
    uint32_t expected_read{0};
    uint8_t* bounce_ptr{nullptr};
};
static_assert(offsetof(OverlappedSlot, ov) == 0, "OVERLAPPED must be the first member of OverlappedSlot");

// EXTENSA_IO_LANES: reader threads for large batches (0 = legacy single-thread 128-read barrier batches).
uint32_t win_io_lanes() {
    static const uint32_t v = []() -> uint32_t {
        if (const char* e = std::getenv("EXTENSA_IO_LANES"); e && e[0] != '\0') {
            const int n = std::atoi(e);
            return static_cast<uint32_t>(std::clamp(n, 0, 16));
        }
        return 4u;
    }();
    return v;
}

// EXTENSA_IO_LANE_QD: reads kept in flight per lane.
uint32_t win_lane_qd() {
    static const uint32_t v = []() -> uint32_t {
        if (const char* e = std::getenv("EXTENSA_IO_LANE_QD"); e && e[0] != '\0') {
            const int n = std::atoi(e);
            return static_cast<uint32_t>(std::clamp(n, 4, 1024));
        }
        return 64u;
    }();
    return v;
}

}  // namespace

struct IoUringStore::WinLane {
    HANDLE iocp{nullptr};
    std::vector<HANDLE> handles;
    uint8_t* bounce{nullptr};
    uint32_t qd{0};
    std::vector<OverlappedSlot> slots;
    std::vector<OVERLAPPED_ENTRY> entries;
    std::vector<uint32_t> free_slots;
    ~WinLane() {
        for (HANDLE h : handles) {
            if (h != nullptr && h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
        }
        if (iocp != nullptr) ::CloseHandle(iocp);
        if (bounce != nullptr) compat::aligned_free_bytes(bounce);
    }
};

IoUringStore::IoUringStore() = default;

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    lanes_.clear();
    lanes_broken_ = false;
    paths_.clear();
    for (void* h : handles_) {
        if (h != nullptr && h != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(h));
        }
    }
    handles_.clear();
    completed_.clear();
    if (iocp_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(iocp_));
        iocp_ = nullptr;
    }
    if (bounce_pool_ != nullptr) {
        compat::aligned_free_bytes(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    HANDLE iocp = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (iocp == nullptr) {
        err = "CreateIoCompletionPort failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    iocp_ = static_cast<void*>(iocp);

    auto open_all = [&](bool direct, bool& rejected_direct) -> bool {
        rejected_direct = false;
        const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                            (direct ? FILE_FLAG_NO_BUFFERING : 0u);
        handles_.reserve(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            HANDLE h = ::CreateFileA(paths[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD gle = ::GetLastError();
                if (direct && (gle == ERROR_INVALID_PARAMETER || gle == ERROR_NOT_SUPPORTED)) {
                    rejected_direct = true;
                    return false;
                }
                err = "IoUringStore CreateFileA(" + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            if (::CreateIoCompletionPort(h, iocp, static_cast<ULONG_PTR>(i), 0) == nullptr) {
                const DWORD gle = ::GetLastError();
                ::CloseHandle(h);
                err = "CreateIoCompletionPort(associate " + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            handles_.push_back(static_cast<void*>(h));
        }
        return true;
    };

    bool actual_direct = use_direct_io;
    bool rejected_direct = false;
    if (!open_all(actual_direct, rejected_direct)) {
        if (rejected_direct && actual_direct) {
            for (void* h : handles_) {
                if (h != nullptr && h != INVALID_HANDLE_VALUE) ::CloseHandle(static_cast<HANDLE>(h));
            }
            handles_.clear();
            actual_direct = false;
            if (!open_all(false, rejected_direct)) {
                close();
                return false;
            }
        } else {
            close();
            return false;
        }
    }

    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    completed_.assign(queue_depth_, 0u);
    paths_ = paths;

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = compat::aligned_alloc_bytes(kBlockAlign, bounce_pool_bytes_);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for IoUringStore FILE_FLAG_NO_BUFFERING bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < handles_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
    HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "CreateEventA failed for sync fallback: " + compat::win32_error_string(::GetLastError());
        return false;
    }

    // Setting low bit of OVERLAPPED.hEvent suppresses posting to the associated IOCP.
    OVERLAPPED ov{};
    ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1u);

    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const DWORD read_len = static_cast<DWORD>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct sync fallback read exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);

        const BOOL ok = ::ReadFile(h, aligned_buf, read_len, nullptr, &ov);
        if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync ReadFile fallback failed: " + compat::win32_error_string(gle);
            return false;
        }
        DWORD xfer = 0;
        if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
            return false;
        }
        ::CloseHandle(ev);
        if (static_cast<uint64_t>(xfer) < head_skip + r.nbytes) {
            err = "short direct sync fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
    const BOOL ok = ::ReadFile(h, r.dst, static_cast<DWORD>(r.nbytes), nullptr, &ov);
    if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync ReadFile fallback failed: " + compat::win32_error_string(gle);
        return false;
    }
    DWORD xfer = 0;
    if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
        return false;
    }
    ::CloseHandle(ev);
    if (static_cast<uint32_t>(xfer) != r.nbytes) {
        err = "short buffered sync fallback read";
        return false;
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::ensure_lanes(uint32_t n, uint32_t qd, std::string& err) {
    while (lanes_.size() < n) {
        auto lane = std::make_unique<WinLane>();
        lane->iocp = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (lane->iocp == nullptr) {
            err = "lane CreateIoCompletionPort failed: " + compat::win32_error_string(::GetLastError());
            return false;
        }
        const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (direct_io_ ? FILE_FLAG_NO_BUFFERING : 0u);
        for (size_t i = 0; i < paths_.size(); ++i) {
            HANDLE h = ::CreateFileA(paths_[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags,
                                     nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                err = "lane CreateFileA(" + paths_[i] + ") failed: " + compat::win32_error_string(::GetLastError());
                return false;
            }
            lane->handles.push_back(h);
            if (::CreateIoCompletionPort(h, lane->iocp, static_cast<ULONG_PTR>(i), 0) == nullptr) {
                err = "lane CreateIoCompletionPort(associate) failed: " + compat::win32_error_string(::GetLastError());
                return false;
            }
        }
        lane->qd = qd;
        if (direct_io_) {
            lane->bounce = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kBlockAlign, static_cast<size_t>(qd) * kMaxBounceBytes));
            if (lane->bounce == nullptr) {
                err = "lane bounce alloc failed";
                return false;
            }
        }
        lane->slots.resize(qd);
        lane->entries.resize(qd);
        lane->free_slots.reserve(qd);
        lanes_.push_back(std::move(lane));
    }
    return true;
}

// Returns 0 on success, 1 on a read error, 2 on a completion timeout (caller falls back to synchronous reads).
int IoUringStore::lane_read(WinLane& L, const IoReadReq* reqs, size_t count, std::string& err) const {
    L.free_slots.clear();
    for (uint32_t i = 0; i < L.qd; ++i) L.free_slots.push_back(L.qd - 1u - i);
    size_t next = 0, inflight = 0;
    bool ok = true;
    while (true) {
        while (ok && inflight < L.qd && next < count) {
            const IoReadReq& r = reqs[next];
            EXTENSA_ASSERT(r.file_index < L.handles.size());
            const uint32_t si = L.free_slots.back();
            L.free_slots.pop_back();
            OverlappedSlot& s = L.slots[si];
            s.ov = OVERLAPPED{};
            s.req_idx = next;
            void* buf = r.dst;
            uint64_t off = r.file_offset;
            uint32_t len = r.nbytes;
            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(len <= kMaxBounceBytes, "direct I/O lane read exceeds bounce slot size");
                s.head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                s.bounce_ptr = L.bounce + static_cast<size_t>(si) * kMaxBounceBytes;
                buf = s.bounce_ptr;
                off = aligned_off;
            } else {
                s.head_skip = 0;
                s.bounce_ptr = nullptr;
            }
            s.expected_read = len;
            s.ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            s.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            if (!::ReadFile(L.handles[r.file_index], buf, static_cast<DWORD>(len), nullptr, &s.ov)) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    err = "lane ReadFile failed: " + compat::win32_error_string(gle);
                    ok = false;
                    L.free_slots.push_back(si);
                    break;
                }
            }
            ++inflight;
            ++next;
        }
        if (inflight == 0) break;
        ULONG removed = 0;
        if (!::GetQueuedCompletionStatusEx(L.iocp, L.entries.data(), static_cast<ULONG>(inflight), &removed,
                                           static_cast<DWORD>(timeout_ms_), FALSE) ||
            removed == 0) {
            const DWORD gle = ::GetLastError();
            for (HANDLE h : L.handles) (void) ::CancelIoEx(h, nullptr);
            while (inflight > 0) {
                ULONG rm = 0;
                if (!::GetQueuedCompletionStatusEx(L.iocp, L.entries.data(), static_cast<ULONG>(inflight), &rm,
                                                   kDefaultTimeoutMs, FALSE) || rm == 0) {
                    break;
                }
                inflight -= rm;
            }
            if (gle == WAIT_TIMEOUT && ok) return 2;
            if (ok) err = "lane GetQueuedCompletionStatusEx failed: " + compat::win32_error_string(gle);
            return 1;
        }
        for (ULONG e = 0; e < removed; ++e) {
            OVERLAPPED* lpov = L.entries[e].lpOverlapped;
            --inflight;
            if (lpov == nullptr) {
                if (ok) err = "lane IOCP returned null OVERLAPPED pointer";
                ok = false;
                continue;
            }
            auto* s = reinterpret_cast<OverlappedSlot*>(lpov);
            const IoReadReq& r = reqs[s->req_idx];
            DWORD xfer = 0;
            if (!::GetOverlappedResult(L.handles[r.file_index], lpov, &xfer, FALSE)) {
                if (ok) err = "lane overlapped read failed: " + compat::win32_error_string(::GetLastError());
                ok = false;
            } else if (static_cast<uint64_t>(xfer) < s->head_skip + r.nbytes) {
                if (ok) err = "short lane read";
                ok = false;
            } else if (direct_io_) {
                std::memcpy(r.dst, s->bounce_ptr + s->head_skip, r.nbytes);
            }
            L.free_slots.push_back(static_cast<uint32_t>(s - L.slots.data()));
        }
    }
    return ok ? 0 : 1;
}

bool IoUringStore::read_batch_lanes(const IoReadReq* reqs, size_t count, uint32_t n_lanes, std::string& err) {
    if (!ensure_lanes(n_lanes, win_lane_qd(), err)) {
        lanes_.clear();
        lanes_broken_ = true;
        err.clear();
        return false;
    }
    std::vector<int> rc(n_lanes, 0);
    std::vector<std::string> errs(n_lanes);
    std::vector<std::thread> th;
    th.reserve(n_lanes);
    const size_t per = (count + n_lanes - 1u) / n_lanes;
    for (uint32_t i = 1; i < n_lanes; ++i) {
        const size_t b = std::min(count, static_cast<size_t>(i) * per);
        const size_t n = std::min(count - b, per);
        th.emplace_back([&, i, b, n]() { rc[i] = lane_read(*lanes_[i], reqs + b, n, errs[i]); });
    }
    rc[0] = lane_read(*lanes_[0], reqs, std::min(count, per), errs[0]);
    for (auto& t : th) t.join();
    bool timed_out = false;
    for (uint32_t i = 0; i < n_lanes; ++i) {
        if (rc[i] == 1) {
            err = errs[i];
            return false;
        }
        if (rc[i] == 2) timed_out = true;
    }
    if (timed_out) {
        // Reads are idempotent: redo the whole batch synchronously and stay on the safe path from now on.
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        return read_batch_pread(reqs, count, err);
    }
    return true;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(iocp_ != nullptr || fallback_to_pread_);
    if (count == 0) return true;
    if (fallback_to_pread_) {
        return read_batch_pread(reqs, count, err);
    }
    if (timeout_ms_ == 0u) {
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        return read_batch_pread(reqs, count, err);
    }
    if (const uint32_t n_lanes = win_io_lanes(); n_lanes >= 1u && count >= kLaneMinReqs && !lanes_broken_) {
        const uint32_t use = static_cast<uint32_t>(std::min<size_t>(n_lanes, count / (kLaneMinReqs / 2u)));
        if (read_batch_lanes(reqs, count, std::max(use, 1u), err)) return true;
        if (!err.empty()) return false;  // real read error; lane setup failure falls through to the legacy path
    }

    HANDLE iocp = static_cast<HANDLE>(iocp_);
    std::vector<OverlappedSlot> slots(queue_depth_);
    std::vector<OVERLAPPED_ENTRY> entries(queue_depth_);

    auto drain_inflight = [&](size_t inflight) {
        if (inflight == 0) return;
        for (void* h : handles_) {
            if (h != nullptr && h != INVALID_HANDLE_VALUE) {
                (void) ::CancelIoEx(static_cast<HANDLE>(h), nullptr);
            }
        }
        size_t drained = 0;
        while (drained < inflight) {
            ULONG removed = 0;
            if (!::GetQueuedCompletionStatusEx(iocp, entries.data(),
                                               static_cast<ULONG>(inflight - drained),
                                               &removed, kDefaultTimeoutMs, FALSE) ||
                removed == 0) {
                break;
            }
            drained += removed;
        }
    };

    size_t offset = 0;
    while (offset < count) {
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::fill(completed_.begin(), completed_.begin() + static_cast<ptrdiff_t>(batch), uint8_t{0});
        size_t submitted = 0;

        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < handles_.size());
            EXTENSA_ASSERT(r.dst != nullptr);

            OverlappedSlot& slot = slots[i];
            slot.ov = OVERLAPPED{};
            slot.req_idx = offset + i;

            void* read_buf = nullptr;
            uint64_t read_off = 0;
            uint32_t read_len = 0;

            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct I/O read exceeds bounce slot size");

                uint8_t* bslot = bounce_pool_ + i * kMaxBounceBytes;
                slot.head_skip = head_skip;
                slot.expected_read = read_len;
                slot.bounce_ptr = bslot;
                read_buf = bslot;
                read_off = aligned_off;
            } else {
                slot.head_skip = 0;
                slot.expected_read = r.nbytes;
                slot.bounce_ptr = nullptr;
                read_buf = r.dst;
                read_off = r.file_offset;
                read_len = r.nbytes;
            }

            slot.ov.Offset = static_cast<DWORD>(read_off & 0xFFFFFFFFull);
            slot.ov.OffsetHigh = static_cast<DWORD>(read_off >> 32);

            HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
            const BOOL ok = ::ReadFile(h, read_buf, static_cast<DWORD>(read_len), nullptr, &slot.ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    err = "IOCP ReadFile failed: " + compat::win32_error_string(gle);
                    drain_inflight(submitted);
                    return false;
                }
            }
            // Note: without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, both synchronous TRUE and
            // ERROR_IO_PENDING post a completion packet to the IOCP.
            ++submitted;
        }

        size_t completed = 0;
        bool batch_ok = true;
        while (completed < submitted) {
            ULONG removed = 0;
            const BOOL gq_ok = ::GetQueuedCompletionStatusEx(
                iocp, entries.data(), static_cast<ULONG>(submitted - completed),
                &removed, static_cast<DWORD>(timeout_ms_), FALSE);
            if (!gq_ok) {
                const DWORD gle = ::GetLastError();
                drain_inflight(submitted - completed);
                if (gle == WAIT_TIMEOUT && batch_ok) {
                    fallback_to_pread_ = true;
                    ++pread_fallback_events_;
                    for (size_t i = 0; i < batch; ++i) {
                        if (!completed_[i]) {
                            if (!pread_one(reqs[offset + i], err)) return false;
                        }
                    }
                    return read_batch_pread(reqs + offset + batch, count - (offset + batch), err);
                }
                if (batch_ok) {
                    err = "GetQueuedCompletionStatusEx failed: " + compat::win32_error_string(gle);
                }
                return false;
            }
            for (ULONG e = 0; e < removed; ++e) {
                OVERLAPPED* lpov = entries[e].lpOverlapped;
                ++completed;
                if (lpov == nullptr) {
                    if (batch_ok) {
                        err = "IOCP returned null OVERLAPPED pointer";
                        batch_ok = false;
                    }
                    continue;
                }
                auto* slot = reinterpret_cast<OverlappedSlot*>(lpov);
                const size_t slot_idx = static_cast<size_t>(slot - slots.data());
                const auto& r = reqs[slot->req_idx];
                HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);

                DWORD xfer = 0;
                if (!::GetOverlappedResult(h, lpov, &xfer, FALSE)) {
                    const DWORD gle = ::GetLastError();
                    if (batch_ok) {
                        err = "IOCP overlapped read failed: " + compat::win32_error_string(gle);
                        batch_ok = false;
                    }
                    continue;
                }
                if (direct_io_) {
                    if (static_cast<uint64_t>(xfer) < slot->head_skip + r.nbytes) {
                        if (batch_ok) {
                            err = "short direct IOCP read";
                            batch_ok = false;
                        }
                        continue;
                    }
                    std::memcpy(r.dst, slot->bounce_ptr + slot->head_skip, r.nbytes);
                } else if (static_cast<uint32_t>(xfer) != r.nbytes) {
                    if (batch_ok) {
                        err = "short buffered IOCP read";
                        batch_ok = false;
                    }
                    continue;
                }
                if (slot_idx < batch) completed_[slot_idx] = 1u;
            }
        }
        if (!batch_ok) return false;
        offset += batch;
    }
    return true;
}

}  // namespace extensa

#else  // !_WIN32 (Linux liburing with timeout + pread fallback — untouched)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace extensa {

namespace {

bool io_prefill_v2_enabled() {
    if (const char* env = std::getenv("EXTENSA_PREFILL_V2"); env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    if (const char* env = std::getenv("EXTENSA_PLE_MT_URING"); env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

uint32_t desired_io_workers() {
    if (const char* env = std::getenv("EXTENSA_IOURING_WORKERS"); env && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v <= 1) return 1u;
        return static_cast<uint32_t>(std::min(v, 16));
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 2u) return 1u;
    return std::clamp<uint32_t>(hw / 2u, 2u, 8u);
}

}  // namespace

struct IoUringStore::MtPool {
    struct Worker {
        std::thread th;
        bool ok{true};
        bool timed_out{false};
        std::string err;
    };

    const IoUringStore* owner{nullptr};
    std::vector<int> fds;
    uint32_t qd{64u};
    bool direct_io{false};
    uint32_t num_workers{0u};

    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    uint64_t job_gen{0u};
    uint32_t workers_done{0u};
    bool stop{false};

    // Active batch parameters (immutable during a generation while workers run)
    const IoReadReq* reqs{nullptr};
    size_t count{0u};
    uint32_t timeout_ms{kDefaultTimeoutMs};

    std::vector<Worker> workers;
    std::atomic<uint32_t> init_ready{0u};
    std::atomic<bool> init_failed{false};
    std::mutex init_err_mu;
    std::string init_err;

    ~MtPool() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++job_gen;
        }
        cv_start.notify_all();
        for (auto& w : workers) {
            if (w.th.joinable()) w.th.join();
        }
        workers.clear();
    }

    void worker_main(uint32_t wid) {
        io_uring ring{};
        bool ring_alive = false;
        {
            io_uring_params params{};
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
            params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
#elif defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN)
            params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
#endif
            int rc = io_uring_queue_init_params(qd, &ring, &params);
            if (rc < 0) {
                rc = io_uring_queue_init(qd, &ring, 0);
            }
            if (rc < 0) {
                init_failed.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(init_err_mu);
                    if (init_err.empty()) {
                        init_err = std::string("worker io_uring_queue_init failed: ") + std::strerror(-rc);
                    }
                }
                init_ready.fetch_add(1u, std::memory_order_release);
                return;
            }
            ring_alive = true;
        }

        uint8_t* bounce_pool = nullptr;
        size_t bounce_bytes = 0u;
        bool fixed_buf = false;
        bool fixed_files = false;
        if (direct_io) {
            bounce_bytes = static_cast<size_t>(qd) * kMaxBounceBytes;
            void* p = nullptr;
            if (::posix_memalign(&p, kBlockAlign, bounce_bytes) != 0 || p == nullptr) {
                io_uring_queue_exit(&ring);
                init_failed.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(init_err_mu);
                    if (init_err.empty()) {
                        init_err = "posix_memalign failed for worker io_uring bounce pool";
                    }
                }
                init_ready.fetch_add(1u, std::memory_order_release);
                return;
            }
            bounce_pool = static_cast<uint8_t*>(p);
            iovec iov{bounce_pool, bounce_bytes};
            if (io_uring_register_buffers(&ring, &iov, 1u) == 0) {
                fixed_buf = true;
            }
        }
        if (!fds.empty() && io_uring_register_files(&ring, fds.data(), static_cast<unsigned>(fds.size())) == 0) {
            fixed_files = true;
        }

        std::vector<Pending> pend(qd);
        std::vector<uint32_t> free_slots(qd);
        std::vector<uint8_t> slot_inflight(qd, 0u);

        init_ready.fetch_add(1u, std::memory_order_release);

        uint64_t seen_gen = 0u;
        for (;;) {
            const IoReadReq* cur_reqs = nullptr;
            size_t cur_count = 0u;
            uint32_t cur_timeout_ms = kDefaultTimeoutMs;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return job_gen != seen_gen; });
                if (stop) break;
                seen_gen = job_gen;
                cur_reqs = reqs;
                cur_count = count;
                cur_timeout_ms = timeout_ms;
            }

            auto& w = workers[wid];
            w.ok = true;
            w.timed_out = false;
            w.err.clear();

            const size_t chunk = (cur_count + num_workers - 1u) / num_workers;
            const size_t s_idx = static_cast<size_t>(wid) * chunk;
            const size_t e_idx = std::min(cur_count, s_idx + chunk);

            if (s_idx < e_idx) {
                if (!ring_alive) {
                    for (size_t i = s_idx; i < e_idx; ++i) {
                        if (!owner->pread_one(cur_reqs[i], w.err)) {
                            w.ok = false;
                            break;
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < qd; ++i) free_slots[i] = i;
                    std::fill(slot_inflight.begin(), slot_inflight.end(), uint8_t{0});
                    uint32_t n_free = qd;
                    size_t next_sub = s_idx;
                    size_t completed = 0u;
                    const size_t total = e_idx - s_idx;
                    constexpr uint32_t kMinBatch = 16u;

                    while (completed < total && w.ok && !w.timed_out) {
                        while (n_free > 0u && next_sub < e_idx) {
                            const size_t req_i = next_sub++;
                            const auto& r = cur_reqs[req_i];
                            if (r.nbytes == 0u) {
                                ++completed;
                                continue;
                            }
                            EXTENSA_ASSERT(r.file_index < fds.size());
                            EXTENSA_ASSERT(r.dst != nullptr);

                            const uint32_t slot = free_slots[--n_free];
                            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                            if (!sqe) {
                                w.err = "worker io_uring_get_sqe returned null";
                                w.ok = false;
                                break;
                            }
                            const int fd_arg = fixed_files ? static_cast<int>(r.file_index) : fds[r.file_index];
                            if (direct_io) {
                                const uint64_t aligned_off =
                                    r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1ull);
                                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                                const uint64_t aligned_end =
                                    (r.file_offset + r.nbytes + kBlockAlign - 1ull) &
                                    ~(static_cast<uint64_t>(kBlockAlign) - 1ull);
                                const uint32_t read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes,
                                                   "O_DIRECT read exceeds bounce slot size");

                                uint8_t* bslot = bounce_pool + static_cast<size_t>(slot) * kMaxBounceBytes;
                                pend[slot] = {req_i, head_skip, read_len, bslot};
                                if (fixed_buf) {
                                    io_uring_prep_read_fixed(sqe, fd_arg, bslot, read_len, aligned_off, 0);
                                } else {
                                    io_uring_prep_read(sqe, fd_arg, bslot, read_len, aligned_off);
                                }
                            } else {
                                pend[slot] = {req_i, 0u, r.nbytes, nullptr};
                                io_uring_prep_read(sqe, fd_arg, r.dst, r.nbytes, r.file_offset);
                            }
                            if (fixed_files) sqe->flags |= IOSQE_FIXED_FILE;
                            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(slot));
                            slot_inflight[slot] = 1u;
                        }
                        if (!w.ok) break;
                        const uint32_t inflight = qd - n_free;
                        if (inflight == 0u) break;

                        const uint32_t want = std::min<uint32_t>(kMinBatch, inflight);
                        __kernel_timespec ts{};
                        ts.tv_sec = static_cast<long long>(cur_timeout_ms / 1000u);
                        ts.tv_nsec = static_cast<long long>((cur_timeout_ms % 1000u) * 1000000ull);
                        io_uring_cqe* cqe_ptr = nullptr;
                        int rc = io_uring_submit_and_wait_timeout(&ring, &cqe_ptr, want, &ts, nullptr);
                        if (rc == -EINTR) {
                            const auto deadline =
                                std::chrono::steady_clock::now() + std::chrono::milliseconds(cur_timeout_ms);
                            while (rc == -EINTR) {
                                const auto now = std::chrono::steady_clock::now();
                                if (now >= deadline) {
                                    rc = -ETIME;
                                    break;
                                }
                                const auto rem_ns =
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                                ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
                                ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
                                rc = io_uring_submit_and_wait_timeout(&ring, &cqe_ptr, 1u, &ts, nullptr);
                            }
                        }

                        unsigned head = 0u;
                        unsigned drained = 0u;
                        io_uring_cqe* cqe = nullptr;
                        io_uring_for_each_cqe(&ring, head, cqe) {
                            const uint64_t slot_idx = io_uring_cqe_get_data64(cqe);
                            const int32_t res = cqe->res;
                            ++drained;
                            if (slot_idx >= qd) {
                                if (w.ok) {
                                    w.err = "worker io_uring returned out-of-range CQE slot index";
                                    w.ok = false;
                                }
                                continue;
                            }
                            const auto& p = pend[slot_idx];
                            const auto& r = cur_reqs[p.req_idx];
                            if (res < 0) {
                                if (w.ok) {
                                    w.err = std::string("worker io_uring read failed: ") + std::strerror(-res);
                                    w.ok = false;
                                }
                            } else if (direct_io) {
                                if (static_cast<uint64_t>(res) < p.head_skip + r.nbytes) {
                                    if (w.ok) {
                                        w.err = "short O_DIRECT worker io_uring read";
                                        w.ok = false;
                                    }
                                } else {
                                    std::memcpy(r.dst, p.bounce_ptr + p.head_skip, r.nbytes);
                                }
                            } else if (static_cast<uint32_t>(res) != r.nbytes) {
                                if (w.ok) {
                                    w.err = "short buffered worker io_uring read";
                                    w.ok = false;
                                }
                            }
                            slot_inflight[slot_idx] = 0u;
                            free_slots[n_free++] = static_cast<uint32_t>(slot_idx);
                            ++completed;
                        }
                        if (drained > 0u) {
                            io_uring_cq_advance(&ring, drained);
                        }

                        if (rc == -ETIME && drained == 0u) {
                            // Genuine stall: exit ring to cancel in-flight SQEs, then finish remaining reqs via pread.
                            io_uring_queue_exit(&ring);
                            ring_alive = false;
                            w.timed_out = true;
                            for (uint32_t s = 0u; s < qd; ++s) {
                                if (slot_inflight[s]) {
                                    if (!owner->pread_one(cur_reqs[pend[s].req_idx], w.err)) {
                                        w.ok = false;
                                        break;
                                    }
                                }
                            }
                            for (size_t i = next_sub; i < e_idx && w.ok; ++i) {
                                if (!owner->pread_one(cur_reqs[i], w.err)) {
                                    w.ok = false;
                                    break;
                                }
                            }
                            break;
                        }
                        if (rc < 0 && rc != -ETIME && w.ok) {
                            w.err = std::string("worker io_uring_submit_and_wait_timeout failed: ") +
                                    std::strerror(-rc);
                            w.ok = false;
                            break;
                        }
                    }

                    // If a non-timeout error occurred with SQEs still inflight, exit ring so bounce_pool stays safe.
                    if (!w.ok && ring_alive && n_free < qd) {
                        io_uring_queue_exit(&ring);
                        ring_alive = false;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                ++workers_done;
                if (workers_done == num_workers) {
                    cv_done.notify_one();
                }
            }
        }

        if (ring_alive) {
            io_uring_queue_exit(&ring);
        }
        if (bounce_pool != nullptr) {
            std::free(bounce_pool);
        }
    }
};

IoUringStore::IoUringStore() = default;

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    mt_pool_.reset();
    if (ring_ != nullptr) {
        io_uring_queue_exit(ring_);
        delete ring_;
        ring_ = nullptr;
    }
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
    pending_.clear();
    completed_.clear();
    if (bounce_pool_ != nullptr) {
        std::free(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    int flags = O_RDONLY | O_CLOEXEC | (use_direct_io ? O_DIRECT : 0);
    fds_.reserve(paths.size());
    bool actual_direct = use_direct_io;
    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), flags);
        if (fd < 0 && use_direct_io && (errno == EINVAL || errno == EPERM)) {
            // Filesystem (e.g. tmpfs) rejected O_DIRECT; fall back cleanly to buffered io_uring.
            actual_direct = false;
            flags = O_RDONLY | O_CLOEXEC;
            fd = ::open(p.c_str(), flags);
        }
        if (fd < 0) {
            err = "IoUringStore open(" + p + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        fds_.push_back(fd);
    }

    ring_ = new io_uring{};
    const int rc = io_uring_queue_init(queue_depth, ring_, 0);
    if (rc < 0) {
        delete ring_;
        ring_ = nullptr;
        err = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    pending_.resize(queue_depth_);
    completed_.assign(queue_depth_, 0u);

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = nullptr;
        if (::posix_memalign(&p, kBlockAlign, bounce_pool_bytes_) != 0 || p == nullptr) {
            err = "posix_memalign failed for IoUringStore O_DIRECT bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
    }

    // Pre-initialize multi-ring worker pool at load time (when queue_depth >= 128, i.e. real PLE store)
    // so zero io_uring_queue_init / register_buffers mmap_lock syscalls ever collide with Layer 0 cuBLASLt init!
    if (queue_depth_ >= 128u && timeout_ms_ > 0u && io_prefill_v2_enabled() && desired_io_workers() > 1u) {
        std::string mt_err;
        (void) ensure_mt_pool(mt_err);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < fds_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    const int fd = fds_[r.file_index];
    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t read_len = static_cast<size_t>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "O_DIRECT pread fallback exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        size_t got = 0;
        const size_t need = head_skip + r.nbytes;
        while (got < need) {
            const ssize_t n =
                ::pread(fd, aligned_buf + got, read_len - got, static_cast<off_t>(aligned_off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = std::string("O_DIRECT pread fallback failed: ") + std::strerror(errno);
                return false;
            }
            if (n == 0) break;
            got += static_cast<size_t>(n);
        }
        if (got < need) {
            err = "short O_DIRECT pread fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    auto* dst_bytes = static_cast<uint8_t*>(r.dst);
    size_t got = 0;
    while (got < r.nbytes) {
        const ssize_t n =
            ::pread(fd, dst_bytes + got, r.nbytes - got, static_cast<off_t>(r.file_offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread fallback failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "short buffered pread fallback read";
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::ensure_mt_pool(std::string& err) {
    if (mt_pool_) return true;
    const uint32_t nw = desired_io_workers();
    if (nw <= 1u) return false;

    auto pool = std::make_unique<MtPool>();
    pool->owner = this;
    pool->fds = fds_;
    pool->qd = std::clamp<uint32_t>(queue_depth_, 32u, 64u);
    pool->direct_io = direct_io_;
    pool->num_workers = nw;
    pool->workers.resize(nw);

    for (uint32_t i = 0u; i < nw; ++i) {
        pool->workers[i].th = std::thread([p = pool.get(), i]() { p->worker_main(i); });
    }
    while (pool->init_ready.load(std::memory_order_acquire) < nw) {
        std::this_thread::yield();
    }
    if (pool->init_failed.load(std::memory_order_acquire)) {
        err = pool->init_err;
        pool->shutdown();
        return false;
    }
    mt_pool_ = std::move(pool);
    return true;
}

bool IoUringStore::read_batch_mt(const IoReadReq* reqs, size_t count, std::string& err) {
    std::string init_err;
    if (!ensure_mt_pool(init_err)) {
        return false;
    }
    MtPool& pool = *mt_pool_;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.reqs = reqs;
        pool.count = count;
        pool.timeout_ms = timeout_ms_;
        pool.workers_done = 0u;
        ++pool.job_gen;
    }
    pool.cv_start.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool.mu);
        pool.cv_done.wait(lk, [&]() { return pool.workers_done == pool.num_workers; });
    }

    bool any_timeout = false;
    bool all_ok = true;
    for (const auto& w : pool.workers) {
        if (w.timed_out) any_timeout = true;
        if (!w.ok && all_ok) {
            all_ok = false;
            err = w.err;
        }
    }
    if (any_timeout) {
        mt_pool_.reset();
        if (ring_ != nullptr) {
            io_uring_queue_exit(ring_);
            delete ring_;
            ring_ = nullptr;
        }
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        std::fprintf(stderr,
                     "[extensa] multi-ring io_uring wait timed out after %u ms; falling back to pread()\n",
                     timeout_ms_);
    }
    return all_ok;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(ring_ != nullptr || fallback_to_pread_);
    if (count == 0) return true;
    if (fallback_to_pread_) {
        return read_batch_pread(reqs, count, err);
    }
    if (count >= 512u && timeout_ms_ > 0u && io_prefill_v2_enabled() && desired_io_workers() > 1u) {
        std::string mt_err;
        if (ensure_mt_pool(mt_err)) {
            return read_batch_mt(reqs, count, err);
        }
    }

    auto teardown_ring = [&]() {
        if (ring_ != nullptr) {
            io_uring_queue_exit(ring_);
            delete ring_;
            ring_ = nullptr;
        }
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
    };

    size_t offset = 0;
    while (offset < count) {
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::memset(completed_.data(), 0, batch);

        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < fds_.size());
            EXTENSA_ASSERT(r.dst != nullptr);

            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const uint32_t read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "O_DIRECT read exceeds bounce slot size");

                uint8_t* slot = bounce_pool_ + i * kMaxBounceBytes;
                pending_[i] = {offset + i, head_skip, read_len, slot};
                if (timeout_ms_ > 0u) {
                    io_uring_sqe* sqe = io_uring_get_sqe(ring_);
                    if (!sqe) {
                        err = "io_uring_get_sqe returned null";
                        teardown_ring();
                        return false;
                    }
                    io_uring_prep_read(sqe, fds_[r.file_index], slot, read_len, aligned_off);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
                }
            } else {
                pending_[i] = {offset + i, 0, r.nbytes, nullptr};
                if (timeout_ms_ > 0u) {
                    io_uring_sqe* sqe = io_uring_get_sqe(ring_);
                    if (!sqe) {
                        err = "io_uring_get_sqe returned null";
                        teardown_ring();
                        return false;
                    }
                    io_uring_prep_read(sqe, fds_[r.file_index], r.dst, r.nbytes, r.file_offset);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
                }
            }
        }

        size_t submitted = 0;
        if (timeout_ms_ > 0u) {
            while (submitted < batch) {
                const int sub = io_uring_submit(ring_);
                if (sub < 0) {
                    if (sub == -EINTR) continue;
                    err = std::string("io_uring_submit failed: ") + std::strerror(-sub);
                    teardown_ring();
                    return false;
                }
                if (sub == 0) {
                    err = "io_uring_submit returned 0 with pending SQEs";
                    teardown_ring();
                    return false;
                }
                submitted += static_cast<size_t>(sub);
            }
        }

        bool batch_ok = true;
        std::string batch_err;
        const size_t expected_cqes = (timeout_ms_ > 0u) ? submitted : batch;
        for (size_t done = 0; done < expected_cqes; ++done) {
            io_uring_cqe* cqe = nullptr;
            int rc = io_uring_peek_cqe(ring_, &cqe);
            if (rc == -EAGAIN) {
                __kernel_timespec ts{};
                if (timeout_ms_ == 0u) {
                    ts.tv_sec = 0;
                    ts.tv_nsec = 1;
                } else {
                    ts.tv_sec = static_cast<long long>(timeout_ms_ / 1000u);
                    ts.tv_nsec = static_cast<long long>((timeout_ms_ % 1000u) * 1000000ull);
                }
                rc = io_uring_wait_cqe_timeout(ring_, &cqe, &ts);
                if (rc == -EINTR) {
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
                    while (rc == -EINTR) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= deadline) {
                            rc = -ETIME;
                            break;
                        }
                        const auto rem_ns =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                        ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
                        ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
                        rc = io_uring_wait_cqe_timeout(ring_, &cqe, &ts);
                    }
                }
            }

            if (rc == -ETIME) {
                // Tear down the stalled ring before pread() so kernel async SQEs are cancelled first
                // and stale CQEs can never corrupt future batches or freed caller buffers.
                teardown_ring();
                if (!batch_ok) {
                    err = batch_err;
                    return false;
                }
                std::fprintf(stderr,
                             "[extensa] io_uring wait timed out after %u ms (%zu/%zu CQEs done); "
                             "falling back to pread()\n",
                             timeout_ms_, done, batch);
                for (size_t i = 0; i < batch; ++i) {
                    if (!completed_[i]) {
                        if (!pread_one(reqs[pending_[i].req_idx], err)) return false;
                    }
                }
                return read_batch_pread(reqs + offset + batch, count - (offset + batch), err);
            }

            if (rc < 0) {
                // Tear down ring before returning so any remaining in-flight kernel DMA is cancelled.
                teardown_ring();
                err = batch_ok ? (std::string("io_uring_wait_cqe_timeout failed: ") + std::strerror(-rc)) : batch_err;
                return false;
            }
            const uint64_t slot_idx = io_uring_cqe_get_data64(cqe);
            const int32_t res = cqe->res;
            io_uring_cqe_seen(ring_, cqe);

            if (res < 0) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = std::string("io_uring read failed: ") + std::strerror(-res);
                }
                continue;
            }
            if (slot_idx >= batch) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = "io_uring returned out-of-range CQE slot index";
                }
                continue;
            }
            const auto& p = pending_[slot_idx];
            const auto& r = reqs[p.req_idx];
            if (direct_io_) {
                if (static_cast<uint64_t>(res) < p.head_skip + r.nbytes) {
                    if (batch_ok) {
                        batch_ok = false;
                        batch_err = "short O_DIRECT io_uring read";
                    }
                    continue;
                }
                if (batch_ok) {
                    std::memcpy(r.dst, p.bounce_ptr + p.head_skip, r.nbytes);
                }
            } else if (static_cast<uint32_t>(res) != r.nbytes) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = "short buffered io_uring read";
                }
                continue;
            }
            completed_[slot_idx] = 1u;
        }
        if (!batch_ok) {
            err = batch_err;
            return false;
        }
        offset += batch;
    }
    return true;
}

}  // namespace extensa

#endif  // _WIN32
