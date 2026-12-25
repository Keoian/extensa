#pragma once

// EXTENSA_MOE_SKIP (opt-in, lossy, default off): skip or substitute low-weight routed experts that miss the VRAM expert
// cache and would run on the CPU in the batched decode / DFlash2 verify MoE. VRAM hits, PCIe-split misses (4+ tokens)
// and the shared expert always run. The policy changes the target distribution (verification stays exact against the
// modified target), so it is never on by default.
//
// Value: off | light | fast | <tau> | comma list of key=value (keys below), e.g. "tau=0.1" or "light,max=3".
//   light = rank=7 (drop a token's 8th expert when it is a CPU miss), fast = tau=0.09 (SKIP.md).
//   tau=F    drop a CPU miss whose router weight (top-8 softmax, renormalised) is < F
//   mass=F   per token, drop the lowest-weight CPU misses while their summed weight stays <= F
//   rank=N   drop CPU misses at router rank >= N (0-based, rank 0 = top-1; 8 = off)
//   max=N    keep at most N CPU misses per token, highest weight first (8 = off)
//   renorm=1 renormalise the token's remaining routed weights (default 0: measured worse, SKIP.md)
//   sub=1    replace each dropped expert with the best VRAM-resident router candidate of rank 8..8+depth-1
//   depth=N  candidate depth for sub (default 8)
// A token's top-1 expert is never dropped. An expert is dropped only when every token routed to it in the batch could
// drop it (the expert's DRAM read is the cost; a kept expert serves all its tokens at no extra cost).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace extensa::models::qwen4_moe {

struct MoeSkipPolicy {
    float tau{0.0f};
    float mass{0.0f};
    uint32_t rank_cap{8u};
    uint32_t max_cpu{8u};
    bool renorm{false};
    bool subst{false};
    uint32_t subst_depth{8u};

    bool enabled() const { return tau > 0.0f || mass > 0.0f || rank_cap < 8u || max_cpu < 8u; }
};

// Shipped presets, measured teacher-forced at 16K against a bit-exact reference (EXTENSA_MOE_DET on): light skips
// ~15% of the CPU experts (mean KL 0.017, top-1 agreement 97.1%, PPL +1.3%), fast ~21% (KL 0.016, 97.3%, PPL +0.6%).
inline MoeSkipPolicy moe_skip_preset_light() {
    MoeSkipPolicy p;
    p.rank_cap = 7u;
    return p;
}
inline MoeSkipPolicy moe_skip_preset_fast() {
    MoeSkipPolicy p;
    p.tau = 0.09f;
    return p;
}

// Parses an EXTENSA_MOE_SKIP value. Empty, "0" and "off" give a disabled policy. Returns false (out unchanged) on a
// malformed value.
inline bool parse_moe_skip(const char* s, MoeSkipPolicy& out, std::string* err = nullptr) {
    MoeSkipPolicy p;
    if (s == nullptr) {
        out = p;
        return true;
    }
    std::string v(s);
    size_t pos = 0u;
    bool any = false;
    while (pos <= v.size()) {
        size_t end = v.find(',', pos);
        if (end == std::string::npos) end = v.size();
        std::string tokn = v.substr(pos, end - pos);
        while (!tokn.empty() && (tokn.front() == ' ')) tokn.erase(tokn.begin());
        while (!tokn.empty() && (tokn.back() == ' ')) tokn.pop_back();
        pos = end + 1u;
        if (tokn.empty()) {
            if (end >= v.size()) break;
            continue;
        }
        any = true;
        const size_t eq = tokn.find('=');
        auto bad = [&](const char* why) {
            if (err != nullptr) *err = std::string("EXTENSA_MOE_SKIP: ") + why + ": '" + tokn + "'";
            return false;
        };
        auto num = [&](const std::string& t, double& d) {
            char* e = nullptr;
            d = std::strtod(t.c_str(), &e);
            return e != nullptr && e != t.c_str() && *e == '\0' && std::isfinite(d);
        };
        if (eq == std::string::npos) {
            double d = 0.0;
            if (tokn == "off" || tokn == "0") {
                p = MoeSkipPolicy{};
            } else if (tokn == "light") {
                p = moe_skip_preset_light();
            } else if (tokn == "fast") {
                p = moe_skip_preset_fast();
            } else if (num(tokn, d)) {
                if (d < 0.0 || d >= 1.0) return bad("tau must be in [0, 1)");
                p.tau = static_cast<float>(d);
            } else {
                return bad("unknown value");
            }
            continue;
        }
        const std::string key = tokn.substr(0, eq);
        double d = 0.0;
        if (!num(tokn.substr(eq + 1u), d)) return bad("not a number");
        if (key == "tau") {
            if (d < 0.0 || d >= 1.0) return bad("tau must be in [0, 1)");
            p.tau = static_cast<float>(d);
        } else if (key == "mass") {
            if (d < 0.0 || d >= 1.0) return bad("mass must be in [0, 1)");
            p.mass = static_cast<float>(d);
        } else if (key == "rank") {
            if (d < 1.0 || d > 8.0) return bad("rank must be in [1, 8]");
            p.rank_cap = static_cast<uint32_t>(d);
        } else if (key == "max") {
            if (d < 1.0 || d > 8.0) return bad("max must be in [1, 8]");
            p.max_cpu = static_cast<uint32_t>(d);
        } else if (key == "renorm") {
            p.renorm = d != 0.0;
        } else if (key == "sub") {
            p.subst = d != 0.0;
        } else if (key == "depth") {
            if (d < 1.0 || d > 64.0) return bad("depth must be in [1, 64]");
            p.subst_depth = static_cast<uint32_t>(d);
        } else {
            return bad("unknown key");
        }
    }
    (void) any;
    out = p;
    return true;
}

// Short human-readable form for logs.
inline std::string moe_skip_describe(const MoeSkipPolicy& p) {
    if (!p.enabled()) return "off";
    char b[160];
    std::snprintf(b, sizeof(b), "tau=%.3g mass=%.3g rank=%u max=%u renorm=%d sub=%d depth=%u", p.tau, p.mass,
                  p.rank_cap, p.max_cpu, p.renorm ? 1 : 0, p.subst ? 1 : 0, p.subst_depth);
    return b;
}

// Decide which routed (token, expert) pairs to drop for one layer of a batch.
//   ids[t*8+k]  routed expert (0..255) of token t at slot k, w[t*8+k] its weight (the 8 weights of a token sum to 1),
//   cpu[e]      1 when expert e misses VRAM and would run on the CPU (only these can be dropped).
// Out: drop[t*8+k] = 1 for a dropped pair, drop_w[t] = summed weight dropped from token t, exp_drop[e] = 1 for a
// dropped expert. Returns the number of dropped experts.
inline uint32_t moe_skip_decide(const MoeSkipPolicy& p, uint32_t batch, const int32_t* ids, const float* w,
                                const uint8_t* cpu, uint8_t* drop, float* drop_w, uint8_t* exp_drop) {
    constexpr uint32_t K = 8u;
    uint8_t keep_exp[256];
    uint8_t seen[256];
    std::memset(keep_exp, 0, sizeof(keep_exp));
    std::memset(seen, 0, sizeof(seen));
    std::memset(exp_drop, 0, 256u);
    for (uint32_t t = 0u; t < batch; ++t) {
        const int32_t* ti = ids + static_cast<size_t>(t) * K;
        const float* tw = w + static_cast<size_t>(t) * K;
        uint8_t* td = drop + static_cast<size_t>(t) * K;
        drop_w[t] = 0.0f;
        uint32_t rank[K];
        for (uint32_t k = 0u; k < K; ++k) {
            uint32_t r = 0u;
            for (uint32_t j = 0u; j < K; ++j) {
                if (tw[j] > tw[k] || (tw[j] == tw[k] && j < k)) ++r;
            }
            rank[k] = r;
            td[k] = 0u;
        }
        // CPU pairs of this token by descending weight (rank order).
        uint32_t order[K];
        uint32_t n_cpu = 0u;
        for (uint32_t r = 0u; r < K; ++r) {
            for (uint32_t k = 0u; k < K; ++k) {
                if (rank[k] == r && cpu[static_cast<uint32_t>(ti[k]) & 255u] != 0u) order[n_cpu++] = k;
            }
        }
        uint8_t droppable[K] = {};
        for (uint32_t i = 0u; i < n_cpu; ++i) {
            const uint32_t k = order[i];
            if (rank[k] == 0u) continue;  // never the top-1
            if (tw[k] < p.tau || rank[k] >= p.rank_cap || i >= p.max_cpu) droppable[k] = 1u;
        }
        if (p.mass > 0.0f) {
            float cum = 0.0f;
            for (uint32_t i = n_cpu; i-- > 0u;) {
                const uint32_t k = order[i];
                if (rank[k] == 0u) break;
                if (cum + tw[k] > p.mass) break;
                cum += tw[k];
                droppable[k] = 1u;
            }
        }
        for (uint32_t i = 0u; i < n_cpu; ++i) {
            const uint32_t k = order[i];
            const uint32_t e = static_cast<uint32_t>(ti[k]) & 255u;
            seen[e] = 1u;
            if (!droppable[k]) keep_exp[e] = 1u;
        }
    }
    uint32_t n_drop = 0u;
    for (uint32_t e = 0u; e < 256u; ++e) {
        if (seen[e] && !keep_exp[e]) {
            exp_drop[e] = 1u;
            ++n_drop;
        }
    }
    if (n_drop == 0u) return 0u;
    for (uint32_t t = 0u; t < batch; ++t) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t i = t * K + k;
            if (exp_drop[static_cast<uint32_t>(ids[i]) & 255u]) {
                drop[i] = 1u;
                drop_w[t] += w[i];
            }
        }
    }
    return n_drop;
}

// Substitutes for one token: up to n_want experts from router ranks 8..8+depth-1 (by logit, ties to the lower id)
// that are VRAM-resident (resident[e] != 0) and not in the token's top-8. Weights are on the top-8 scale:
// exp(l_c - l_top1) / sum_top8 exp(l_i - l_top1). Returns the number picked.
inline uint32_t moe_skip_pick_subst(const float* logits, const int32_t* top8, const uint8_t* resident, uint32_t n_want,
                                    uint32_t depth, int32_t* out_ids, float* out_w) {
    if (n_want == 0u) return 0u;
    float lmax = -INFINITY;
    for (uint32_t k = 0u; k < 8u; ++k) lmax = std::max(lmax, logits[static_cast<uint32_t>(top8[k]) & 255u]);
    if (!std::isfinite(lmax)) return 0u;
    double z = 0.0;
    for (uint32_t k = 0u; k < 8u; ++k) z += std::exp(static_cast<double>(logits[static_cast<uint32_t>(top8[k]) & 255u] - lmax));
    z = std::max(z, 6.103515625e-5);
    uint8_t taken[256];
    std::memset(taken, 0, sizeof(taken));
    for (uint32_t k = 0u; k < 8u; ++k) taken[static_cast<uint32_t>(top8[k]) & 255u] = 1u;
    uint32_t got = 0u;
    for (uint32_t r = 0u; r < depth && got < n_want; ++r) {
        // r-th best expert outside the top-8
        int32_t best = -1;
        float bv = -INFINITY;
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (taken[e]) continue;
            const float v = std::isnan(logits[e]) ? -INFINITY : logits[e];
            if (best < 0 || v > bv) {
                best = static_cast<int32_t>(e);
                bv = v;
            }
        }
        if (best < 0) break;
        taken[best] = 1u;
        if (resident[best] == 0u) continue;
        out_ids[got] = best;
        out_w[got] = static_cast<float>(std::exp(static_cast<double>(bv - lmax)) / z);
        ++got;
    }
    return got;
}

}  // namespace extensa::models::qwen4_moe
