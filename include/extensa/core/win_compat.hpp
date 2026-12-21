#pragma once

// Portable OS compatibility shim for Extensa.
// Provides zero-overhead 1:1 passthrough to POSIX on Linux and native Win32/Winsock2
// implementations on Windows (_WIN32) with zero MSYS/MinGW dependency.
//
// Define EXTENSA_WIN_COMPAT_NET before including this header in translation units
// that use socket/networking helpers (keeps <winsock2.h> out of CUDA .cu files).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#define EXTENSA_RESTRICT __restrict
#define EXTENSA_FORCEINLINE __forceinline
#else
#define EXTENSA_RESTRICT __restrict__
#define EXTENSA_FORCEINLINE __attribute__((always_inline)) inline
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#ifdef EXTENSA_WIN_COMPAT_NET
#include <winsock2.h>
#include <ws2tcpip.h>
#endif
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#include <algorithm>
#include <climits>
#include <csignal>
#else
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef EXTENSA_WIN_COMPAT_NET
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif
#endif

namespace extensa::compat {

#ifdef _WIN32
using ssize_t = std::ptrdiff_t;
using socket_t = uintptr_t;
inline constexpr socket_t kInvalidSocket = ~static_cast<socket_t>(0);
inline constexpr const char* kVulkanLibName = "vulkan-1.dll";
#else
using ssize_t = ::ssize_t;
using socket_t = int;
inline constexpr socket_t kInvalidSocket = -1;
inline constexpr const char* kVulkanLibName = "libvulkan.so.1";
#endif

// ---------------------------------------------------------------------------
// Error formatting
// ---------------------------------------------------------------------------

#ifdef _WIN32
inline std::string win32_error_string(DWORD code) {
    char* buf = nullptr;
    const DWORD len = ::FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg;
    if (len > 0 && buf != nullptr) {
        msg.assign(buf, len);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n' || msg.back() == ' ')) {
            msg.pop_back();
        }
    } else {
        msg = "Win32 error " + std::to_string(static_cast<unsigned long>(code));
    }
    if (buf != nullptr) ::LocalFree(buf);
    return msg;
}
#endif

// ---------------------------------------------------------------------------
// Aligned memory allocation & hugepage hints
// ---------------------------------------------------------------------------

inline void* aligned_alloc_bytes(size_t alignment, size_t size) {
    if (size == 0) return nullptr;
#ifdef _WIN32
    return ::_aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, size) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_bytes(void* p) {
    if (p == nullptr) return;
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

inline void advise_hugepage(void* p, size_t size) {
#ifdef _WIN32
    (void) p;
    (void) size;
#else
    if (p != nullptr && size > 0) {
        (void) ::madvise(p, size, MADV_HUGEPAGE);
    }
#endif
}

// ---------------------------------------------------------------------------
// Host RAM & disk space queries
// ---------------------------------------------------------------------------

// Diagnostic: cumulative page faults (soft + hard) of this process; 0 where unsupported.
inline uint64_t process_page_fault_count() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (::K32GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PageFaultCount;
#endif
    return 0;
}

// ---------------------------------------------------------------------------

inline void query_host_mem_bytes(uint64_t& total_bytes, uint64_t& available_bytes, uint64_t& swap_free_bytes) {
    total_bytes = 0;
    available_bytes = 0;
    swap_free_bytes = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        available_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        swap_free_bytes = (ms.ullAvailPageFile > ms.ullAvailPhys)
                              ? static_cast<uint64_t>(ms.ullAvailPageFile - ms.ullAvailPhys)
                              : 0ull;
    }
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemTotal:") total_bytes = kb * 1024ull;
        else if (key == "MemAvailable:") available_bytes = kb * 1024ull;
        else if (key == "SwapFree:") swap_free_bytes = kb * 1024ull;
    }
#endif
}

inline bool query_free_disk_bytes(const char* path, uint64_t& free_bytes) {
    free_bytes = 0;
    if (path == nullptr || path[0] == '\0') return false;
#ifdef _WIN32
    ULARGE_INTEGER avail{};
    if (!::GetDiskFreeSpaceExA(path, &avail, nullptr, nullptr)) return false;
    free_bytes = static_cast<uint64_t>(avail.QuadPart);
    return true;
#else
    struct statvfs st{};
    if (::statvfs(path, &st) != 0) return false;
    free_bytes = static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Dynamic library loading (Vulkan iGPU)
// ---------------------------------------------------------------------------

inline void* dl_open(const char* name) {
#ifdef _WIN32
    return static_cast<void*>(::LoadLibraryA(name));
#else
    return ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* dl_sym(void* lib, const char* sym) {
    if (lib == nullptr) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib), sym));
#else
    return ::dlsym(lib, sym);
#endif
}

inline void dl_close(void* lib) {
    if (lib == nullptr) return;
#ifdef _WIN32
    ::FreeLibrary(static_cast<HMODULE>(lib));
#else
    ::dlclose(lib);
#endif
}

// ---------------------------------------------------------------------------
// CPU thread affinity & topology discovery
// ---------------------------------------------------------------------------

inline void pin_thread_to_cpu(uint32_t cpu_idx) {
#ifdef _WIN32
    if (cpu_idx < 64u) {
        const DWORD_PTR mask = static_cast<DWORD_PTR>(1ull) << cpu_idx;
        (void) ::SetThreadAffinityMask(::GetCurrentThread(), mask);
    }
#else
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_idx, &cpuset);
    (void) ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

#ifdef _WIN32
// Extract physical core SMT sibling groups and hybrid P/E sets on Windows via
// GetLogicalProcessorInformationEx so cpu_nvfp4::build_cpu_topology_plan() applies
// identical physical-core selection & headroom rules on Linux and Windows.
inline void query_windows_cpu_topology(uint32_t hw,
                                       std::vector<uint32_t>& p_cores,
                                       std::vector<uint32_t>& e_cores,
                                       std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    p_cores.clear();
    e_cores.clear();
    siblings_by_cpu.assign(hw, {});

    uint64_t l3_mask = 0;
    DWORD len = 0;
    (void) ::GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationCache,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD off = 0;
            while (off + sizeof(DWORD) <= len) {
                const auto* info =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                    info->Cache.GroupMask.Group == 0) {
                    l3_mask |= static_cast<uint64_t>(info->Cache.GroupMask.Mask);
                }
                off += info->Size;
            }
        }
    }

    struct CoreRec {
        uint8_t eff_class;
        bool has_l3;
        std::vector<uint32_t> cpus;
    };
    std::vector<CoreRec> cores;
    uint8_t max_eff = 0;
    uint8_t min_eff = 255;

    len = 0;
    (void) ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD off = 0;
            while (off + sizeof(DWORD) <= len) {
                const auto* info =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationProcessorCore &&
                    info->Processor.GroupCount >= 1 &&
                    info->Processor.GroupMask[0].Group == 0) {
                    const uint64_t mask = static_cast<uint64_t>(info->Processor.GroupMask[0].Mask);
                    std::vector<uint32_t> sibs;
                    for (uint32_t bit = 0; bit < 64u; ++bit) {
                        if ((mask & (1ull << bit)) != 0) sibs.push_back(bit);
                    }
                    if (!sibs.empty()) {
                        for (uint32_t c : sibs) {
                            if (c >= siblings_by_cpu.size()) siblings_by_cpu.resize(c + 1u);
                            siblings_by_cpu[c] = sibs;
                        }
                        const uint8_t ec = static_cast<uint8_t>(info->Processor.EfficiencyClass);
                        const bool has_l3 = (l3_mask == 0) || ((mask & l3_mask) != 0);
                        if (has_l3) {
                            max_eff = std::max(max_eff, ec);
                            min_eff = std::min(min_eff, ec);
                        }
                        cores.push_back({ec, has_l3, std::move(sibs)});
                    }
                }
                off += info->Size;
            }
        }
    }

    // Populate p_cores / e_cores only on hybrid CPUs (multiple efficiency classes or LP-E cores lacking L3).
    bool has_non_l3 = false;
    for (const auto& cr : cores) {
        if (!cr.has_l3) {
            has_non_l3 = true;
            break;
        }
    }
    if (!cores.empty() && (max_eff > min_eff || has_non_l3)) {
        for (const auto& cr : cores) {
            if (!cr.has_l3) continue;
            auto& dst = (cr.eff_class == max_eff) ? p_cores : e_cores;
            for (uint32_t c : cr.cpus) dst.push_back(c);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Process / environment helpers (for tests & defaults)
// ---------------------------------------------------------------------------

inline uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

inline void set_env(const char* name, const char* value) {
#ifdef _WIN32
    (void) ::_putenv_s(name, value ? value : "");
#else
    (void) ::setenv(name, value ? value : "", 1);
#endif
}

inline void unset_env(const char* name) {
#ifdef _WIN32
    (void) ::_putenv_s(name, "");
#else
    (void) ::unsetenv(name);
#endif
}

inline const char* user_home_dir() {
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') return home;
#ifdef _WIN32
    if (const char* up = std::getenv("USERPROFILE"); up && up[0] != '\0') return up;
#endif
    return nullptr;
}

// ---------------------------------------------------------------------------
// Signal / console ctrl-C handling
// ---------------------------------------------------------------------------

namespace detail {
inline void (*g_stop_callback)() = nullptr;

inline void posix_signal_trampoline(int) {
    if (g_stop_callback != nullptr) g_stop_callback();
}

#ifdef _WIN32
inline BOOL WINAPI win32_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            if (g_stop_callback != nullptr) g_stop_callback();
            return TRUE;
        default:
            return FALSE;
    }
}
#endif
}  // namespace detail

inline void install_stop_signal_handlers(void (*on_stop)()) {
    detail::g_stop_callback = on_stop;
    std::signal(SIGINT, detail::posix_signal_trampoline);
    std::signal(SIGTERM, detail::posix_signal_trampoline);
#ifdef _WIN32
    (void) ::SetConsoleCtrlHandler(detail::win32_ctrl_handler, TRUE);
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif
}

// ---------------------------------------------------------------------------
// Networking / Winsock2 compatibility (only enabled with EXTENSA_WIN_COMPAT_NET)
// ---------------------------------------------------------------------------

#ifdef EXTENSA_WIN_COMPAT_NET

#ifdef _WIN32
struct WsaGuard {
    bool ok{false};
    WsaGuard() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) ::WSACleanup();
    }
    WsaGuard(const WsaGuard&) = delete;
    WsaGuard& operator=(const WsaGuard&) = delete;
};

inline bool ensure_sockets_initialized() {
    static WsaGuard guard;
    return guard.ok;
}
#else
inline bool ensure_sockets_initialized() { return true; }
#endif

inline int socket_last_error() {
#ifdef _WIN32
    return ::WSAGetLastError();
#else
    return errno;
#endif
}

inline bool socket_err_is_eintr(int err_code) {
#ifdef _WIN32
    return err_code == WSAEINTR;
#else
    return err_code == EINTR;
#endif
}

inline bool socket_err_is_wouldblock(int err_code) {
#ifdef _WIN32
    return err_code == WSAEWOULDBLOCK;
#else
    return err_code == EAGAIN || err_code == EWOULDBLOCK;
#endif
}

inline std::string socket_error_string(int err_code) {
#ifdef _WIN32
    return win32_error_string(static_cast<DWORD>(err_code));
#else
    return std::strerror(err_code);
#endif
}

inline void close_socket(socket_t s) {
    if (s == kInvalidSocket) return;
#ifdef _WIN32
    ::closesocket(static_cast<SOCKET>(s));
#else
    ::close(s);
#endif
}

inline ssize_t socket_send(socket_t s, const void* buf, size_t len) {
#ifdef _WIN32
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
    return static_cast<ssize_t>(::send(static_cast<SOCKET>(s), static_cast<const char*>(buf), chunk, 0));
#else
    return ::send(s, buf, len, MSG_NOSIGNAL);
#endif
}

inline ssize_t socket_recv(socket_t s, void* buf, size_t len, int flags = 0) {
#ifdef _WIN32
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
    return static_cast<ssize_t>(::recv(static_cast<SOCKET>(s), static_cast<char*>(buf), chunk, flags));
#else
    return ::recv(s, buf, len, flags);
#endif
}

inline void set_reuse_addr(socket_t s) {
    int opt = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(s), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
}

inline void set_tcp_nodelay(socket_t s) {
    int nodelay = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(s), IPPROTO_TCP, TCP_NODELAY,
                 reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
}

inline void set_socket_timeout_ms(socket_t s, int opt_name, uint32_t timeout_ms) {
#ifdef _WIN32
    const DWORD ms = static_cast<DWORD>(timeout_ms);
    ::setsockopt(static_cast<SOCKET>(s), SOL_SOCKET, opt_name, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, opt_name, &tv, sizeof(tv));
#endif
}

// Poll a single socket for readability (POLLIN). Returns >0 if ready, 0 on timeout, <0 on error.
inline int socket_poll_read(socket_t s, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(s);
    pfd.events = POLLRDNORM;
    return ::WSAPoll(&pfd, 1, timeout_ms);
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    return ::poll(&pfd, 1, timeout_ms);
#endif
}

// Non-blocking peer disconnect check.
inline bool socket_is_disconnected(socket_t s) {
    if (s == kInvalidSocket) return true;
#ifdef _WIN32
    // Note: WSAPoll rejects POLLHUP/POLLERR in .events with WSAEINVAL; they are always returned in .revents.
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(s);
    pfd.events = POLLRDNORM;
    int rc = 0;
    do {
        rc = ::WSAPoll(&pfd, 1, 0);
    } while (rc < 0 && ::WSAGetLastError() == WSAEINTR);
    if (rc < 0) return true;
    if (rc == 0) return false;

    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return true;
    }
    if ((pfd.revents & POLLRDNORM) != 0) {
        u_long nb = 1;
        ::ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb);
        char b = 0;
        const int n = ::recv(static_cast<SOCKET>(s), &b, 1, MSG_PEEK);
        const int werr = (n < 0) ? ::WSAGetLastError() : 0;
        nb = 0;
        ::ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb);
        if (n == 0) return true;
        if (n < 0 && werr != WSAEWOULDBLOCK && werr != WSAEINTR) {
            return true;
        }
    }
    return false;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN | POLLHUP | POLLERR
#ifdef POLLRDHUP
                 | POLLRDHUP
#endif
        ;
    int rc = 0;
    do {
        rc = ::poll(&pfd, 1, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return true;
    if (rc == 0) return false;

    short disconnect_mask = POLLERR | POLLHUP | POLLNVAL;
#ifdef POLLRDHUP
    disconnect_mask |= POLLRDHUP;
#endif
    if ((pfd.revents & disconnect_mask) != 0) {
        return true;
    }
    if ((pfd.revents & POLLIN) != 0) {
        char b = 0;
        const ::ssize_t n = ::recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true;
        }
    }
    return false;
#endif
}

// Create a connected pair of stream sockets (AF_UNIX socketpair on POSIX, loopback TCP pair on Windows).
inline bool create_socket_pair(socket_t out[2]) {
    out[0] = kInvalidSocket;
    out[1] = kInvalidSocket;
    if (!ensure_sockets_initialized()) return false;
#ifdef _WIN32
    SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == INVALID_SOCKET) return false;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listener, 1) != 0) {
        ::closesocket(listener);
        return false;
    }
    int addr_len = sizeof(addr);
    if (::getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &addr_len) != 0) {
        ::closesocket(listener);
        return false;
    }

    SOCKET client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (client == INVALID_SOCKET) {
        ::closesocket(listener);
        return false;
    }
    if (::connect(client, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::closesocket(client);
        ::closesocket(listener);
        return false;
    }

    SOCKET server = ::accept(listener, nullptr, nullptr);
    ::closesocket(listener);
    if (server == INVALID_SOCKET) {
        ::closesocket(client);
        return false;
    }

    out[0] = static_cast<socket_t>(server);
    out[1] = static_cast<socket_t>(client);
    set_tcp_nodelay(out[0]);
    set_tcp_nodelay(out[1]);
    return true;
#else
    int fds[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return false;
    out[0] = fds[0];
    out[1] = fds[1];
    return true;
#endif
}

#endif  // EXTENSA_WIN_COMPAT_NET

}  // namespace extensa::compat
