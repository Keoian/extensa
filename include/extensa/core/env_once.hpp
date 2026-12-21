#pragma once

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

}  // namespace extensa
