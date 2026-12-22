#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace extensa {

// Environment switches read on every speculative round, cached at first use: std::getenv costs ~2.7 us per call on
// Windows with ~100 variables (MSVC CRT lock + scan), and the engine never changes its environment. Use as a static
// local: `static EnvOnce e{"EXTENSA_X"}; if (const char* v = e.get()) ...`. EXTENSA_ENV_PER_ROUND=1 reads the
// variable on every call again (the old behavior).
struct EnvOnce {
    const char* name;
    bool init{false};
    bool has{false};
    std::string val{};

    static bool per_round() {
        static const bool on = [] {
            const char* e = std::getenv("EXTENSA_ENV_PER_ROUND");
            return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
        }();
        return on;
    }

    const char* get() {
        if (per_round()) return std::getenv(name);
        if (!init) {
            init = true;
            const char* v = std::getenv(name);
            has = (v != nullptr);
            if (has) val = v;
        }
        return has ? val.c_str() : nullptr;
    }
};

// EXTENSA_ENV("NAME"): cached std::getenv for switches read per layer or per round (the *_enabled() helpers).
// The extensa binary's main() turns caching on at startup (env_cache_flag); the engine never changes its own
// environment. Off (every call reads the environment, the old behavior) in the unit-test binary, whose tests toggle
// switches with _putenv_s/setenv between cases, and with EXTENSA_ENV_CACHE_ALL=0 or EXTENSA_ENV_PER_ROUND=1.
inline std::atomic<bool>& env_cache_flag() {
    static std::atomic<bool> f{false};
    return f;
}
// Uncached reads through EXTENSA_ENV (diagnostic count for EXTENSA_ROUND_TRACE).
inline std::atomic<uint64_t>& env_uncached_reads() {
    static std::atomic<uint64_t> n{0};
    return n;
}
struct EnvSnap {
    bool has{false};
    std::string val{};
    explicit EnvSnap(const char* name) {
        const char* v = std::getenv(name);
        has = (v != nullptr);
        if (has) val = v;
    }
    const char* get() const { return has ? val.c_str() : nullptr; }
};
inline const char* env_uncached(const char* name) {
    env_uncached_reads().fetch_add(1u, std::memory_order_relaxed);
    return std::getenv(name);
}

}  // namespace extensa

#define EXTENSA_ENV(name)                                                                              \
    (::extensa::env_cache_flag().load(std::memory_order_relaxed)                                           \
         ? ([]() -> const char* {                                                                           \
               static const ::extensa::EnvSnap s_env_snap_(name);                                           \
               return s_env_snap_.get();                                                                    \
           }())                                                                                             \
         : ::extensa::env_uncached(name))
