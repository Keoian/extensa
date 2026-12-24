#pragma once

// EXTENSA_MOE_SKIP: parser, drop decision (expert-level, CPU misses only, top-1 kept, renormalisation mass) and
// substitute pick (CPU only).

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/moe_skip.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace extensa::tests {

inline void test_moe_skip_policy() {
    using namespace extensa::models::qwen4_moe;
    std::printf("[TEST] moe_skip policy parse / decide / substitute\n");

    // 1. Parser.
    MoeSkipPolicy p;
    std::string err;
    EXTENSA_ASSERT(parse_moe_skip(nullptr, p) && !p.enabled());
    EXTENSA_ASSERT(parse_moe_skip("", p) && !p.enabled());
    EXTENSA_ASSERT(parse_moe_skip("off", p) && !p.enabled());
    EXTENSA_ASSERT(parse_moe_skip("0", p) && !p.enabled());
    EXTENSA_ASSERT(parse_moe_skip("light", p) && p.enabled() && p.rank_cap == 7u && p.tau == 0.0f && !p.renorm);
    EXTENSA_ASSERT(parse_moe_skip("fast", p) && p.enabled() && std::fabs(p.tau - 0.09f) < 1e-7f && !p.renorm);
    EXTENSA_ASSERT(parse_moe_skip("0.05", p) && std::fabs(p.tau - 0.05f) < 1e-7f && !p.renorm && !p.subst);
    EXTENSA_ASSERT(parse_moe_skip("tau=0.03, max=3,sub=1,depth=4,renorm=1", p));
    EXTENSA_ASSERT(std::fabs(p.tau - 0.03f) < 1e-7f && p.max_cpu == 3u && p.subst && p.subst_depth == 4u && p.renorm);
    EXTENSA_ASSERT(parse_moe_skip("light,max=3", p) && p.rank_cap == 7u && p.max_cpu == 3u);
    EXTENSA_ASSERT(parse_moe_skip("fast,sub=1", p) && p.tau == moe_skip_preset_fast().tau && p.subst);
    EXTENSA_ASSERT(moe_skip_describe(MoeSkipPolicy{}) == "off");
    EXTENSA_ASSERT(parse_moe_skip("rank=6", p) && p.enabled() && p.rank_cap == 6u);
    EXTENSA_ASSERT(parse_moe_skip("mass=0.1", p) && p.enabled());
    EXTENSA_ASSERT(parse_moe_skip("sub=1", p) && !p.enabled());  // substitution alone drops nothing
    const MoeSkipPolicy keep = p;
    for (const char* bad : {"1.5", "-0.1", "tau=abc", "max=0", "rank=9", "depth=0", "foo", "bogus=1", "0.05x"}) {
        MoeSkipPolicy q = keep;
        EXTENSA_ASSERT(!parse_moe_skip(bad, q, &err));
        EXTENSA_ASSERT(!err.empty());
        EXTENSA_ASSERT(q.subst == keep.subst && q.rank_cap == keep.rank_cap);  // unchanged on error
    }

    // 2. One token, all eight experts miss VRAM (CPU), weights in rank order.
    const float w1[8] = {0.40f, 0.20f, 0.10f, 0.08f, 0.07f, 0.06f, 0.05f, 0.04f};
    const int32_t id1[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    uint8_t cpu[256] = {};
    for (int i = 10; i < 18; ++i) cpu[i] = 1u;
    uint8_t drop[16 * 8];
    float dw[16];
    uint8_t ed[256];
    MoeSkipPolicy q;
    q.tau = 0.065f;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu, drop, dw, ed) == 3u);
    for (int k = 0; k < 8; ++k) EXTENSA_ASSERT(drop[k] == (k >= 5 ? 1u : 0u));
    EXTENSA_ASSERT(std::fabs(dw[0] - 0.15f) < 1e-6f);
    EXTENSA_ASSERT(ed[15] && ed[16] && ed[17] && !ed[14] && !ed[10]);

    // Top-1 is never dropped, even with a huge threshold or a per-token cap of 1.
    q.tau = 0.9f;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu, drop, dw, ed) == 7u);
    EXTENSA_ASSERT(drop[0] == 0u && std::fabs(dw[0] - 0.60f) < 1e-5f);
    q = MoeSkipPolicy{};
    q.max_cpu = 1u;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu, drop, dw, ed) == 7u && drop[0] == 0u);

    // VRAM hits (cpu = 0) are never dropped.
    uint8_t cpu_part[256] = {};
    cpu_part[12] = cpu_part[16] = cpu_part[17] = 1u;
    q = MoeSkipPolicy{};
    q.tau = 0.2f;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu_part, drop, dw, ed) == 3u);
    for (int k = 0; k < 8; ++k) EXTENSA_ASSERT(drop[k] == ((k == 2 || k == 6 || k == 7) ? 1u : 0u));
    EXTENSA_ASSERT(std::fabs(dw[0] - 0.19f) < 1e-6f);

    // Per-token cap counts CPU misses only, highest weight first: keep 12, drop 16 and 17.
    q = MoeSkipPolicy{};
    q.max_cpu = 1u;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu_part, drop, dw, ed) == 2u);
    EXTENSA_ASSERT(drop[2] == 0u && drop[6] == 1u && drop[7] == 1u);

    // Rank cap: CPU misses at rank >= 6.
    q = MoeSkipPolicy{};
    q.rank_cap = 6u;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu, drop, dw, ed) == 2u && drop[6] && drop[7] && !drop[5]);

    // Mass budget: lowest first while the sum stays <= 0.1 -> 0.04 + 0.05 (0.06 would exceed).
    q = MoeSkipPolicy{};
    q.mass = 0.1f;
    EXTENSA_ASSERT(moe_skip_decide(q, 1u, id1, w1, cpu, drop, dw, ed) == 2u);
    EXTENSA_ASSERT(std::fabs(dw[0] - 0.09f) < 1e-6f && drop[6] && drop[7] && !drop[5]);

    // 3. Expert level: expert 17 is low weight for token 0 but top-2 for token 1 -> kept for both. Expert 16 is low for
    // both tokens -> dropped from both.
    const int32_t id2[16] = {10, 11, 12, 13, 14, 15, 16, 17, 20, 17, 21, 22, 23, 24, 25, 16};
    const float w2[16] = {0.40f, 0.20f, 0.10f, 0.08f, 0.07f, 0.06f, 0.05f, 0.04f,
                          0.40f, 0.20f, 0.10f, 0.08f, 0.07f, 0.06f, 0.05f, 0.04f};
    uint8_t cpu2[256] = {};
    cpu2[16] = cpu2[17] = 1u;
    q = MoeSkipPolicy{};
    q.tau = 0.065f;
    EXTENSA_ASSERT(moe_skip_decide(q, 2u, id2, w2, cpu2, drop, dw, ed) == 1u);
    EXTENSA_ASSERT(ed[16] && !ed[17]);
    EXTENSA_ASSERT(drop[6] == 1u && drop[7] == 0u && drop[9] == 0u && drop[15] == 1u);
    EXTENSA_ASSERT(std::fabs(dw[0] - 0.05f) < 1e-6f && std::fabs(dw[1] - 0.04f) < 1e-6f);

    // Nothing to drop -> 0, drop flags cleared, masses 0.
    uint8_t none[256] = {};
    q.tau = 0.5f;
    EXTENSA_ASSERT(moe_skip_decide(q, 2u, id2, w2, none, drop, dw, ed) == 0u);
    for (int i = 0; i < 16; ++i) EXTENSA_ASSERT(drop[i] == 0u);
    EXTENSA_ASSERT(dw[0] == 0.0f && dw[1] == 0.0f);

    // 4. Substitute pick: top-8 = experts 0..7 (logits 8..1), rank 8.. = experts 8.. (logits 0, -1, ...).
    float lg[256];
    for (int e = 0; e < 256; ++e) lg[e] = 8.0f - static_cast<float>(e);
    const int32_t top8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t res[256] = {};
    res[3] = 1u;   // in the top-8: never a substitute
    res[9] = 1u;   // rank 9
    res[11] = 1u;  // rank 11
    res[40] = 1u;  // beyond depth 8
    int32_t sid[8];
    float sw[8];
    EXTENSA_ASSERT(moe_skip_pick_subst(lg, top8, res, 3u, 8u, sid, sw) == 2u);
    EXTENSA_ASSERT(sid[0] == 9 && sid[1] == 11);
    double z = 0.0;
    for (int k = 0; k < 8; ++k) z += std::exp(static_cast<double>(lg[k] - 8.0f));
    EXTENSA_ASSERT(std::fabs(sw[0] - std::exp(-9.0) / z) < 1e-7 && std::fabs(sw[1] - std::exp(-11.0) / z) < 1e-7);
    EXTENSA_ASSERT(sw[0] > sw[1] && sw[0] < 0.01f);
    EXTENSA_ASSERT(moe_skip_pick_subst(lg, top8, res, 1u, 8u, sid, sw) == 1u && sid[0] == 9);
    EXTENSA_ASSERT(moe_skip_pick_subst(lg, top8, res, 3u, 2u, sid, sw) == 1u && sid[0] == 9);  // depth 2: ranks 8, 9
    EXTENSA_ASSERT(moe_skip_pick_subst(lg, top8, res, 0u, 8u, sid, sw) == 0u);
    EXTENSA_ASSERT(moe_skip_pick_subst(lg, top8, res, 4u, 64u, sid, sw) == 3u && sid[2] == 40);

    std::printf("[PASS] moe_skip policy parse / decide / substitute\n");
}

}  // namespace extensa::tests
