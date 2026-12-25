#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/env_once.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/spec_iso.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <thread>

namespace extensa::models::qwen4_moe {

void dflash2_draft_ktrace_dump(FILE* f, void* base_ev);  // dflash2.cpp (EXTENSA_ROUND_TRACE_K & 2)
void round_trace_xmark(int i);  // EXTENSA_ROUND_TRACE host sub-mark (X line), no-op when tracing is off
bool layer_graph_enabled();  // EXTENSA_LAYER_GRAPH (below)
bool lmhead_graph_enabled();  // EXTENSA_LMHEAD_GRAPH (below)
bool tail_graph_enabled();    // EXTENSA_TAIL_GRAPH (below)
bool commit_graph_enabled();  // EXTENSA_COMMIT_GRAPH (below)

namespace {

// C++20 zero-overhead hooks for Phase 13A integration (compiles cleanly standalone on feat/p13b
// and binds automatically to Qwen4Engine's Phase 13A methods/constants when merged!).
template <typename EngineT>
inline bool maybe_stage_nvme_kv_pages(EngineT* self,
                                      uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool compact_blocks,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    if constexpr (requires(EngineT& e) {
                      { e.has_nvme_spilled_kv() } -> std::convertible_to<bool>;
                      { e.stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err) } -> std::convertible_to<bool>;
                  }) {
        if (self->has_nvme_spilled_kv()) {
            return self->stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err);
        }
    }
    return true;
}

template <typename EngineT>
constexpr size_t gpu_pen_unique_cap() {
    if constexpr (requires { EngineT::kMaxGpuPenUnique; }) {
        return EngineT::kMaxGpuPenUnique;
    } else {
        return 16384u;
    }
}

// Phase 14B: Thread-local handoff from resolve_and_run_moe_batch() -> forward_chunk() so MoE combine fuses
// directly into HC post-residual + next RMSNorm with zero edits to engine.hpp!
struct PendingMoeCombine {
    const Qwen4Engine* owner{nullptr};
    uint32_t has_gpu_mask{0u};
    uint32_t has_cpu_mask{0u};
    bool cpu_out_f16{false};
    bool defer_combine{false};
    bool valid{false};
};

thread_local PendingMoeCombine tl_pending_moe_combine{};

// EXTENSA_FUSED_COMBINE=0: keep the two-launch MoE combine (add_gated_shared_batch + post-residual RMSNorm) even
// under EXTENSA_DECODE_FUSE_V2. Both forms give byte-identical R / xn (unit check phase14b_decode_fuse_v2).
bool fused_moe_combine_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_FUSED_COMBINE");
        return !(env != nullptr && env[0] == '0');
    }();
    return on;
}

// Per-round LRFU decay of the expert residency score, opt-in fast mode (EXTENSA_LRFU_FAST_DECAY=1, default off):
// 0.97 per round in both states while fewer than EXTENSA_LRFU_FAST_DECAY_SLOTS (default 2600, i.e. 64K+ context on
// the reference system) expert slots are active. It raises the VRAM hit rate 2-4 points with ~2x the promotions.
// With the layer-gated promotion DMA (EXTENSA_PROMO_GATE) fixed 128K generate runs were 3.3% faster, but live
// sessions only 0.6% (64K/128K, ~1.5 se) and it changes which experts run on the CPU, so it stays opt-in (PROMO.md).
// EXTENSA_LRFU_DECAY / EXTENSA_LRFU_SPIKE_DECAY (0.5, 1] override the fast steady / spike values.
uint32_t lrfu_fast_decay_max_slots() {
    static const uint32_t v = [] {
        const char* on = std::getenv("EXTENSA_LRFU_FAST_DECAY");
        if (on == nullptr || on[0] != '1') return 0u;
        const char* env = std::getenv("EXTENSA_LRFU_FAST_DECAY_SLOTS");
        return (env != nullptr && env[0] != '\0') ? static_cast<uint32_t>(std::strtoul(env, nullptr, 10)) : 2600u;
    }();
    return v;
}

double lrfu_decay_from_env(const char* name, double fast) {
    if (const char* env = std::getenv(name); env != nullptr && env[0] != '\0') {
        const double v = std::strtod(env, nullptr);
        if (v > 0.5 && v <= 1.0) return v;
    }
    return fast;
}

// EXTENSA_SPLIT_TRACE=<file>: per verify layer, host timings + routing (hit/miss experts), and per round the
// GPU-side gaps from three events per layer (A = router D2H done, B = GPU hits enqueued, C = CPU result ready).
struct SplitTrace {
    FILE* f{nullptr};
    bool init{false};
    void* evA[64]{};
    void* evB[64]{};
    void* evC[64]{};
    uint8_t rec[64]{};
    uint64_t round{0};
    std::chrono::steady_clock::time_point t0{};
    FILE* get() {
        if (!init) {
            init = true;
            if (const char* p = std::getenv("EXTENSA_SPLIT_TRACE"); p && p[0]) {
                f = std::fopen(p, "w");
                t0 = std::chrono::steady_clock::now();
                std::string e;
                for (int i = 0; i < 64; ++i) {
                    cuda_event_create(evA[i], e);
                    cuda_event_create(evB[i], e);
                    cuda_event_create(evC[i], e);
                }
            }
        }
        return f;
    }
    double us(std::chrono::steady_clock::time_point t) const {
        return std::chrono::duration<double, std::micro>(t - t0).count();
    }
    // Emit the previous round's GPU gaps (all events of that round completed before its verify result was read).
    void harvest(uint32_t n_layers) {
        if (!f) return;
        bool any = false;
        for (uint32_t l = 0; l < n_layers; ++l) any |= (rec[l] == 7u);
        if (!any) return;
        std::fprintf(f, "G %llu", static_cast<unsigned long long>(round));
        for (uint32_t l = 0; l < n_layers; ++l) {
            if (rec[l] != 7u || !cuda_event_query_ready(evC[l])) {
                std::fprintf(f, " -");
            } else {
                const float ab = cuda_event_elapsed_ms(evA[l], evB[l]);
                const float bc = cuda_event_elapsed_ms(evB[l], evC[l]);
                const float cn = (l + 1u < n_layers && rec[l + 1u] == 7u) ? cuda_event_elapsed_ms(evC[l], evA[l + 1u]) : -1.0f;
                std::fprintf(f, " %.0f/%.0f/%.0f", ab * 1000.0f, bc * 1000.0f, cn * 1000.0f);
            }
            rec[l] = 0u;
        }
        std::fprintf(f, "\n");
    }
};
SplitTrace g_split_trace{};

// EXTENSA_ROUND_TRACE=<file> (diagnostic, off by default): one "R" line per DFlash2 round with host phase marks
// (us from round entry) and GPU event times (us from the round's first event), plus one "Y" line with the per-layer
// GPU marks S (layer enqueue start), A (router D2H done), H (shared + VRAM-hit experts done), P (CPU result ready).
// GPU events of a round are read at the start of the next round (all of them completed before its verify sync).
struct RoundTrace {
    enum Fixed : int { kD0 = 0, kD1, kV0, kL0, kLm0, kLm1, kAcc, kNumFixed };
    enum Host : int { hD0 = 0, hD1, hV0, hFc0, hL0, hFc1, hV1, hC1, hEnd, kNumHost };
    FILE* f{nullptr};
    bool init{false};
    void* evf[kNumFixed]{};
    void* evS[64]{};
    void* evA[64]{};
    void* evH[64]{};
    void* evP[64]{};
    void* evR[64]{};
    void* evQ[64]{};
    uint8_t recf[kNumFixed]{};
    uint8_t rec[64]{};
    // EXTENSA_ROUND_TRACE_K=1 (bit 0) adds one "K" line per round: per layer, GPU marks after each pre-MoE kernel
    // group. Bit 1 (K=2/3) adds one "J" line with the drafter graph's marks (dflash2.cpp).
    static constexpr int kNumK = 20;
    bool kon{false};
    void* evK[64][kNumK]{};
    uint32_t recK[64]{};
    std::chrono::steady_clock::time_point tbase{}, t0{};
    double h[kNumHost]{};
    double rw_us{0.0}, cpu_us{0.0}, ple_us{0.0}, l0_rw_us{0.0}, q8w_us{0.0};
    uint64_t ple_reads0{0}, ple_hits0{0}, promos0{0};
    uint64_t ev0{0}, tp0{0}, pf0{0};
    uint32_t utail{0};  // CPU-computed experts read from the pageable arena tail this round
    double ple_io0{0.0};
    uint32_t umiss{0}, lmiss{0};
    // EXTENSA_ROUND_TRACE_K bit 2 (K=4): one "H" line per round, per layer host marks in us from round start:
    // S layer start, E segment submitted (graph launched / last eager launch), J CPU job of the previous layer joined,
    // W router wait returned, D CPU job dispatched, C that job's CPU time (us).
    bool hon{false};
    bool nolayer{false};
    float lh[64][6]{};
    uint32_t cpu_layer{0};
    void lm(uint32_t l, int k) { if (hon && on() && l < 64u) lh[l][k] = static_cast<float>(since(t0)); }
    std::string pend;
    std::string cline;   // window diagnostic "C" line (see EXTENSA_SPEC_W_CYCLE), emitted before the X line
    bool active{false};  // inside a speculative round
    // X line (host sub-marks, us from round entry; -1 = not reached): x[0] = previous round end -> this call,
    // x[1] = call entry -> round start (trace harvest), x[2..] = marks inside the round (see xmark calls).
    static constexpr int kNumX = 32;
    double x[kNumX]{};
    std::chrono::steady_clock::time_point t_end_abs{};
    uint64_t env0{0};  // EXTENSA_ENV uncached reads at round start (x[25] = reads in the round)
    void xm(int i) { if (on() && i >= 0 && i < kNumX) x[i] = since(t0); }
    FILE* get() {
        if (!init) {
            init = true;
            if (const char* p = std::getenv("EXTENSA_ROUND_TRACE"); p && p[0]) {
                f = std::fopen(p, "w");
                tbase = std::chrono::steady_clock::now();
                std::string e;
                for (auto& ev : evf) cuda_event_create(ev, e);
                for (int i = 0; i < 64; ++i) {
                    cuda_event_create(evS[i], e);
                    cuda_event_create(evA[i], e);
                    cuda_event_create(evH[i], e);
                    cuda_event_create(evP[i], e);
                    cuda_event_create(evR[i], e);
                    cuda_event_create(evQ[i], e);
                }
                if (const char* k = std::getenv("EXTENSA_ROUND_TRACE_K"); k && (std::atoi(k) & 4) != 0) hon = true;
                // K bit 3 (K=8): no per-layer GPU marks (Y line), so the R line costs a few events per round only.
                if (const char* k = std::getenv("EXTENSA_ROUND_TRACE_K"); k && (std::atoi(k) & 8) != 0) nolayer = true;
                if (const char* k = std::getenv("EXTENSA_ROUND_TRACE_K"); k && (std::atoi(k) & 1) != 0) {
                    kon = true;
                    for (int i = 0; i < 64; ++i)
                        for (int j = 0; j < kNumK; ++j) cuda_event_create(evK[i][j], e);
                }
            }
        }
        return f;
    }
    bool on() const { return f != nullptr && active; }
    double since(std::chrono::steady_clock::time_point a) const {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
    }
    void mark(int i) { if (on()) h[i] = since(t0); }
    void gpu(int i, void* stream) {
        if (!on()) return;
        std::string e;
        (void) cuda_event_record(evf[i], stream, e);
        recf[i] = 1u;
    }
    void gpu_layer(void** arr, uint32_t l, uint8_t bit, void* stream) {
        if (!on() || l >= 64u || nolayer) return;
        std::string e;
        (void) cuda_event_record(arr[l], stream, e);
        rec[l] |= bit;
    }
    void kmark(uint32_t l, int k, void* stream) {
        if (!kon || !on() || l >= 64u || k < 0 || k >= kNumK) return;
        std::string e;
        (void) cuda_event_record(evK[l][k], stream, e);
        recK[l] |= (1u << k);
    }
    float rel(void* ev) const { return cuda_event_elapsed_ms(evf[kD0], ev) * 1000.0f; }
    // Emit the pending round: host part composed at round end + GPU marks read now.
    void harvest(uint32_t n_layers) {
        if (!f) return;
        if (pend.empty()) {
            for (auto& r : recf) r = 0u;
            for (auto& r : rec) r = 0u;
            for (auto& r : recK) r = 0u;
            return;
        }
        if (!cline.empty()) std::fputs(cline.c_str(), f);
        cline.clear();
        std::fputs(pend.c_str(), f);
        if (recf[kD0]) {
            for (int i = 1; i < kNumFixed; ++i) {
                if (recf[i]) std::fprintf(f, " %.0f", rel(evf[i]));
                else std::fputs(" -1", f);
            }
            std::fputs("\nY", f);
            for (uint32_t l = 0; l < n_layers; ++l) {
                void* arrs[6] = {evS[l], evA[l], evH[l], evP[l], evR[l], evQ[l]};
                std::fputc(' ', f);
                for (int k = 0; k < 6; ++k) {
                    if (rec[l] & (1u << k)) std::fprintf(f, "%s%.0f", k ? "/" : "", rel(arrs[k]));
                    else std::fprintf(f, "%s-", k ? "/" : "");
                }
            }
            if (hon) {
                std::fputs("\nH", f);
                for (uint32_t l = 0; l < n_layers; ++l) {
                    std::fprintf(f, " %.0f/%.0f/%.0f/%.0f/%.0f/%.0f", lh[l][0], lh[l][1], lh[l][2], lh[l][3], lh[l][4], lh[l][5]);
                }
            }
            if (kon) {
                std::fputs("\nK", f);
                for (uint32_t l = 0; l < n_layers; ++l) {
                    std::fputc(' ', f);
                    bool first = true;
                    for (int k = 0; k < kNumK; ++k) {
                        if (!(recK[l] & (1u << k))) continue;
                        std::fprintf(f, "%s%d:%.1f", first ? "" : ",", k, cuda_event_elapsed_ms(evf[kD0], evK[l][k]) * 1000.0f);
                        first = false;
                    }
                    if (first) std::fputc('-', f);
                }
            }
            dflash2_draft_ktrace_dump(f, evf[kD0]);
        }
        for (auto& r : recK) r = 0u;
        std::fputc('\n', f);
        std::fflush(f);
        pend.clear();
        for (auto& r : recf) r = 0u;
        for (auto& r : rec) r = 0u;
    }
};
RoundTrace g_round_trace{};

// EXTENSA_SPEC_W_CYCLE=<w1,w2,...> (diagnostic, off by default): from DFlash2 round EXTENSA_SPEC_W_CYCLE_START (engine
// round counter, default 0) on, every plain DFlash2 round verifies exactly the next window of the list (capped at the
// block), without Branch B or a tree, so one run measures the round cost of each W at one context. Rounds in
// [EXTENSA_SPEC_W_FULL_START, EXTENSA_SPEC_W_CYCLE_START) verify the full block (acceptance labels for replay).
// Output stays exact (only the window changes); acceptance and speed are not representative. Pair with
// EXTENSA_ROUND_TRACE (C lines) and EXTENSA_SPEC_TRACE (per-slot draft probabilities) for an offline replay.
struct SpecWCycle {
    uint32_t w[16]{};
    uint32_t n{0u};
    uint64_t start{0u};
    uint64_t full_start{~0ull};
};
const SpecWCycle& spec_w_cycle() {
    static const SpecWCycle c = [] {
        SpecWCycle r{};
        const char* e = std::getenv("EXTENSA_SPEC_W_CYCLE");
        if (e == nullptr || e[0] == '\0') return r;
        const char* q = e;
        while (*q != '\0' && r.n < 16u) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);
            if (end == q) break;
            if (v >= 2 && v <= 16) r.w[r.n++] = static_cast<uint32_t>(v);
            q = (*end == ',') ? end + 1 : end;
            if (*end != ',') break;
        }
        if (const char* s0 = std::getenv("EXTENSA_SPEC_W_CYCLE_START"); s0 != nullptr && s0[0] != '\0') {
            r.start = static_cast<uint64_t>(std::max(0L, std::strtol(s0, nullptr, 10)));
        }
        if (const char* s1 = std::getenv("EXTENSA_SPEC_W_FULL_START"); s1 != nullptr && s1[0] != '\0') {
            r.full_start = static_cast<uint64_t>(std::max(0L, std::strtol(s1, nullptr, 10)));
        }
        return r;
    }();
    return c;
}

// EXTENSA_TAIL_TRACE=<file> (diagnostic, off by default): a background thread writes, every 2 s, the time (us since the
// round trace base), resident 4 KiB pages of the pageable expert-arena tail (QueryWorkingSetEx), tail pages, process
// page faults, locked tail bytes (EXTENSA_LOCK_TAIL=1) and the query time (us).
void start_tail_sampler(const PinnedArena& arena, std::chrono::steady_clock::time_point tbase) {
    static bool started = false;
    if (started) return;
    started = true;
    const char* p = std::getenv("EXTENSA_TAIL_TRACE");
    if (p == nullptr || p[0] == '\0') return;
    FILE* f = std::fopen(p, "w");
    if (f == nullptr) return;
    // EXTENSA_WS_WATCH=1 additionally classifies every working-set fault (GetWsChangesEx, polled every 10 ms) by
    // address: pinned arena prefix / pageable tail / anything else, written as "W" lines every 2 s.
    const char* ww = std::getenv("EXTENSA_WS_WATCH");
    if (ww != nullptr && ww[0] == '1') {
#ifdef _WIN32
        if (::K32InitializeProcessForWsWatch(::GetCurrentProcess())) {
            std::thread([f, &arena, tbase]() {
                std::vector<PSAPI_WS_WATCH_INFORMATION_EX> buf(65536);
                uint64_t c_pre = 0, c_tail = 0, c_oth = 0, overflows = 0;
                auto last = std::chrono::steady_clock::now();
                for (;;) {
                    DWORD cb = static_cast<DWORD>(buf.size() * sizeof(buf[0]));
                    if (::K32GetWsChangesEx(::GetCurrentProcess(), buf.data(), &cb)) {
                        const uintptr_t b = reinterpret_cast<uintptr_t>(arena.host_base());
                        const uintptr_t pe = b + arena.pinned_bytes(), ce = b + arena.capacity();
                        for (const auto& w : buf) {
                            if (w.BasicInfo.FaultingPc == nullptr && w.BasicInfo.FaultingVa == nullptr) break;
                            const uintptr_t va = reinterpret_cast<uintptr_t>(w.BasicInfo.FaultingVa) & ~uintptr_t(1);
                            if (va >= b && va < pe) ++c_pre;
                            else if (va >= pe && va < ce) ++c_tail;
                            else ++c_oth;
                        }
                    } else if (::GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
                        ++overflows;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (now - last >= std::chrono::seconds(2)) {
                        std::fprintf(f, "W %.0f %llu %llu %llu %llu\n",
                                     std::chrono::duration<double, std::micro>(now - tbase).count(),
                                     static_cast<unsigned long long>(c_pre), static_cast<unsigned long long>(c_tail),
                                     static_cast<unsigned long long>(c_oth), static_cast<unsigned long long>(overflows));
                        std::fflush(f);
                        last = now;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }).detach();
        }
#endif
    }
    std::thread([f, &arena, tbase]() {
        for (;;) {
            uint64_t tot = 0;
            const auto t = std::chrono::steady_clock::now();
            const int64_t res = arena.tail_resident_pages(&tot);
            const double q_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
            std::fprintf(f, "T %.0f %lld %llu %llu %llu %.0f\n",
                         std::chrono::duration<double, std::micro>(t - tbase).count(), static_cast<long long>(res),
                         static_cast<unsigned long long>(tot),
                         static_cast<unsigned long long>(compat::process_page_fault_count()),
                         static_cast<unsigned long long>(arena.locked_bytes()), q_us);
            std::fflush(f);
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }).detach();
}

struct ScopedPendingMoeCombineClear {
    ~ScopedPendingMoeCombineClear() { tl_pending_moe_combine = {}; }
};

// EXTENSA_LOOKAHEAD_TRACE=<file> (diagnostic, off by default; it synchronizes the stream every verify layer, so the
// timing of a traced run is not representative): router lookahead study. Per verify layer L, one binary record with
// the actual top-8 per token and their residency, then the top-16 of four predictors with their residency:
//   p0 router(L) on layer L's attention input, p1 router(L+1) on layer L's attention input,
//   p2 router(L+1) on layer L's MoE input, p3 router(L+2) on layer L's MoE input.
struct LookaheadTrace {
    static constexpr uint32_t kMaxB = 16u;
    static constexpr uint32_t kNumPred = 4u;
    static constexpr uint32_t kTop = 16u;
    FILE* f = nullptr;
    bool tried = false;
    float* d_attn = nullptr;    // [kNumLayers][kMaxB][kHiddenSize]
    float* d_logits = nullptr;  // [kNumPred][kMaxB][kNumExperts]
    std::vector<float> h_logits;
    uint32_t round = 0u;
    bool on() {
        if (!tried) {
            tried = true;
            const char* p = std::getenv("EXTENSA_LOOKAHEAD_TRACE");
            if (p != nullptr && p[0] != '\0') f = std::fopen(p, "wb");
        }
        return f != nullptr;
    }
    bool alloc(std::string& err) {
        using S = Qwen4A3BShape;
        if (d_attn != nullptr) return true;
        if (!cuda_malloc_dev(reinterpret_cast<void**>(&d_attn),
                             static_cast<uint64_t>(S::kNumLayers) * kMaxB * S::kHiddenSize * sizeof(float), err))
            return false;
        if (!cuda_malloc_dev(reinterpret_cast<void**>(&d_logits),
                             static_cast<uint64_t>(kNumPred) * kMaxB * S::kNumExperts * sizeof(float), err))
            return false;
        h_logits.assign(static_cast<size_t>(kNumPred) * kMaxB * S::kNumExperts, 0.0f);
        return true;
    }
};
LookaheadTrace g_la_trace{};

// EXTENSA_DET_TRACE=<file> (diagnostic, off by default): per verify MoE layer, FNV-1a hashes of the MoE input, the
// router result, the GPU part (hits, then hits + PCIe split) and the CPU part, with stream syncs between the stages.
struct DetTrace {
    bool init{false};
    FILE* f{nullptr};
    uint64_t call{0};
    FILE* get() {
        if (!init) {
            init = true;
            const char* p = std::getenv("EXTENSA_DET_TRACE");
            if (p != nullptr && p[0] != '\0') f = std::fopen(p, "ab");
        }
        return f;
    }
};
DetTrace g_det_trace{};

uint64_t det_fnv(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

void det_trace_mark(const char* s) {
    if (FILE* f = g_det_trace.get()) {
        std::fprintf(f, "# %s\n", s);
        std::fflush(f);
        g_det_trace.call = 0;
    }
}

void round_trace_xmark(int i) { g_round_trace.xm(i); }
bool round_trace_on() { return g_round_trace.on(); }
void round_trace_xset(int i, double v) {
    if (g_round_trace.on() && i >= 0 && i < RoundTrace::kNumX) g_round_trace.x[i] = v;
}

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
    }
    if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, stream_, err)) return false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // B3: Dedicated zero-sync all_vram path for B=1 decode on 24-96 GB GPUs:
    // 0 D2H, 0 ev_router_ syncs, 0 host grouping, 0 LRFU/heap updates!
    const auto& el = w_->expert_layout;
    const bool all_vram_1 = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                             w_->sc6_outlier_count == 0u &&
                             d_expert_to_slot_ != nullptr && w_->expert_cache_vram.base() != nullptr);
    if (all_vram_1) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        prof_start();
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, stream_, err)) return false;
        } else {
            if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err))
                return false;
        }
        if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                d_router_logits_, d_router_ids_, d_router_weights_,
                d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                w_->expert_cache_vram.base(), el.slot_bytes, 1u,
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
            return false;
        }
        if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
        if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
        if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err))
            return false;
        prof_end(stats_.prof_router_shared_ms);

        prof_start();
        const bool use_sm61_q8 = blas_.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = (static_cast<size_t>(S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = (static_cast<size_t>(S::kTopK) * S::kMoeInter + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_b_moe_inter_, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/false,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        prof_end(stats_.prof_moe_gpu_ms);
        stats_.expert_cache_hits += S::kTopK;
        stats_.decode_expert_hits += S::kTopK;
        return kernels::add_gated_shared_batch(d_block_out_, d_shared_out_, d_shared_gate_scalar_, nullptr,
                                               1u, 0u, S::kHiddenSize, 1u, stream_, err);
    }

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (lw.router_gate_q6.blocks != nullptr) {
        if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, stream_, err)) return false;
    } else {
        if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    }
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(ev_router_, err)) return false;
    }

    // Complete any finished background LRFU VRAM promotions (race-free).
    if (!drain_round_promotions(/*blocking=*/false, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active && cuda_event_query_ready(ps.ev_done)) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    if (layer_idx == 0 && (++lrfu_step_counter_ & 15ull) == 0) {
        lrfu_inv_decay_ /= 0.96;
        maybe_rescale_lrfu();
    }
    const float tok_inc = static_cast<float>(lrfu_inv_decay_);

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        expert_lrfu_[gid] += tok_inc;
        expert_session_hits_[gid] += 1.0;
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            heap_update(static_cast<uint32_t>(slot));
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
            ++stats_.decode_expert_hits;
        } else {
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * el.slot_bytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
            ++stats_.decode_expert_misses;
        }
    }

    // --expert-store mmap: queue async readahead for every missed slot up front (overlaps with GPU hits)
    // so the CPU pool faults whole in-flight slots instead of ~430 serial 4 KiB MADV_RANDOM faults each.
    if (w_->pinned_experts.is_file_backed()) {
        for (uint32_t i = 0; i < n_miss; ++i) {
            w_->pinned_experts.advise_willneed_if_cold(static_cast<uint64_t>(miss_gids[i]) * el.slot_bytes,
                                                       el.slot_bytes);
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     el.gate_data_off, el.gate_scale_off,
                                     el.up_data_off, el.up_scale_off,
                                     el.down_data_off, el.down_scale_off,
                                     el.meta_off, stream_, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        cpu_pool_.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              el.gate_data_off, el.gate_scale_off,
                              el.up_data_off, el.up_scale_off,
                              el.down_data_off, el.down_scale_off,
                              el.meta_off);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        if (cpu_check_mode_ != 0u && !cpu_check_single(miss_slots, miss_weights, n_miss, err)) return false;

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   stream_, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (w_->is_expert_cpu_only(gid)) continue;
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else if (!heap_slot_.empty()) {
                // Stage 4 C1: Exact O(log N) global minimum victim from indexed binary min-heap!
                const uint32_t cand = heap_slot_[0];
                if (!is_used_slot(static_cast<int32_t>(cand)) && expert_lrfu_[gid] >= heap_min_score() * 1.05f) {
                    victim = heap_pop_min();
                }
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;

            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;

            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
            if (w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, copy_stream_, err)) return false;
            } else {
                std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, copy_stream_, err)) return false;
            }
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (!ple_anchor_prefetch_wait(err)) return false;
    if (promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) return false;
    if (pos_ < 0 || static_cast<uint32_t>(pos_) >= max_ctx_) {
        err = "context length exceeded (max_ctx=" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (suffix_req_last_pos_ >= 0 && pos_ < suffix_req_last_pos_ && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }
    if (!wait_commit_on_stream(err)) return false;
    if (drafter_ && drafter_->has_pending_commit()) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
    }
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + 1u, err)) return false;

    const float eps = w_->config.rms_norm_eps;

    // Compute PLE row IDs now and update n-gram predecessor window.
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, prev_tok1_, prev_tok2_, w_->ple, ple_rows);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = w_->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, w_->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_key_proj, d_ple_emb_, d_ple_key_raw_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, w_->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_val_proj, d_ple_emb_, d_ple_val_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_R_, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, stream_, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_q6(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.gdn_z, d_mixed_, d_gdn_z_, stream_, err)) return false;
            if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_mixed_, d_gdn_alpha_, d_gdn_beta_in_,
                                           1u, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                return false;
            if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, stream_, err)) {
                return false;
            }
            if (gdn_state_fp16_) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                       d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                       d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                       d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                   d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                   d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                   d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
            }
            if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_q6(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.idx_qk, d_mixed_, d_idx_qk_, stream_, err)) return false;

            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, nullptr, nullptr, nullptr, nullptr, pos_,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               d_idx_tail_[qsa_idx], nullptr, pos_,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                               stream_, err, kv, rope_delta_)) {
                return false;
            }

            const int32_t seq_len = pos_ + 1;
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, pos_, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, w_->config.rope_theta, stream_, err, kv, rope_delta_,
                                                 nullptr, d_b_tmp8192_)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                           sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                           false, static_cast<uint32_t>(pos_), err)) {
                return false;
            }
            const uint32_t single_split_floats = static_cast<uint32_t>(
                std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, nullptr, nullptr, nullptr, nullptr,
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                  d_b_tmp8192_, single_split_floats)) {
                return false;
            }
            if (!ops::gemv_q6(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
            return false;
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // Fused MLP Hyper-Connection Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && compute_logits) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_R_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (drafter_) {
        if (!drafter_->commit(1, pos_, stream_, err)) return false;
    }

    if (compute_logits) {
        prof_start();
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err, attn_xn_ready)) return false;
        if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++pos_;
    const size_t old_hist = history_tokens_.size();
    history_tokens_.push_back(token_id);
    ngram_index_range(old_hist, history_tokens_.size());
    ++stats_.tokens_processed;
    return true;
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready,
                                            uint16_t* mixed_f16_out, bool inject_ready, bool inject_std_order,
                                            uint8_t* q8pkt16_dev, bool* q8pkt16_written) {
    if (q8pkt16_written != nullptr) *q8pkt16_written = false;
    if (batch > 8u) q8pkt16_dev = nullptr;
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_b_R_, hc.hc_norm, d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch)) {
            return false;
        }
    }
    const bool do_inject = has_inject && !inject_ready;
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = std::min<uint32_t>(8u, batch - off);
        // Fused 4-way Split-K Q6 hc.down + block_inject (68 blocks) + 2-tile 64/52-block hc.up + silu + pre_gated_mix -> 2 kernels!
        // Uses d_b_hc_gate_ (completely free here!) for the 32 KB split-K partial. Zero d_w_bf16_scratch_ needed!
        if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up,
                                             d_b_xn_ + static_cast<size_t>(off) * S::kHcStreamDim,
                                             d_b_hc_gate_,
                                             d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                             b, stream_, err,
                                             do_inject ? hc.block_inject : nullptr,
                                             do_inject ? (d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount) : nullptr,
                                             (mixed_f16_out != nullptr) ? (mixed_f16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                                             do_inject && inject_std_order, q8pkt16_dev, q8pkt16_written)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode, bool pre_moe_graphed,
                                            bool mlp_x_f16_ready) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];
    const auto& el = w_->expert_layout;

    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const bool all_vram = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                           w_->sc6_outlier_count == 0u);
    const bool join_prof = (profile_ && verify_mode);
    FILE* const trf = verify_mode ? g_split_trace.get() : nullptr;
    if (trf && layer_idx == 0u) {
        g_split_trace.harvest(Qwen4A3BShape::kNumLayers);
        ++g_split_trace.round;
    }
    const auto tr_entry = trf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool tr_b_done = false;
    double tr_cpu_us = 0.0;
    double tr_pre_us = -1.0;
    uint32_t tr_u_pcie = 0u;
    static const bool disable_dev_plan = (std::getenv("EXTENSA_DISABLE_DEV_PLAN") != nullptr &&
                                          std::atoi(std::getenv("EXTENSA_DISABLE_DEV_PLAN")) != 0);
    static const bool force_midround = (std::getenv("EXTENSA_MIDROUND_PROMO") != nullptr &&
                                        std::atoi(std::getenv("EXTENSA_MIDROUND_PROMO")) != 0);
    const bool fuse_v2 = decode_fuse_v2_enabled();
    // EXTENSA_MOE_DET: grouped down launches accumulate in d_moe_det_acc_ (zeroed at init); moe_det_flush adds it to
    // d_b_block_out_ and re-zeroes it once per layer before the combine. Flushing an untouched accumulator adds zeros.
    unsigned long long* const det = (moe_det_ && d_moe_det_acc_ != nullptr && batch <= kMaxPrefillBatch) ? d_moe_det_acc_ : nullptr;
    // Hits recorded in a decode graph (EXTENSA_DECODE_GRAPH=1) keep the accumulator pointer of their capture, so with
    // pre-MoE graphs the flush always runs when the accumulator exists.
    bool det_flushed = (det == nullptr) && !(pre_moe_graphed && d_moe_det_acc_ != nullptr);
    auto det_flush = [&]() -> bool {
        if (det_flushed) return true;
        det_flushed = true;
        return ops::moe_det_flush(d_moe_det_acc_, d_b_block_out_, batch * S::kHiddenSize, stream_, err);
    };

    // B3: Dedicated zero-sync all_vram path for 24-96 GB GPUs where all 10,240 experts fit in VRAM!
    // Uses moe_router_top8_and_plan_batch directly on d_expert_to_slot_ (identity gid -> gid) with
    // 0 D2H copies, 0 ev_router_ syncs, 0 host grouping, and 0 LRFU/heap updates!
    if (all_vram && !disable_dev_plan && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
        batch <= kMaxVerifyWindow) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !blas_.is_sm61()) ? d_x_bf16_scratch_ : nullptr;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, err, router_x_f16)) return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
                return false;
        }
        if (fuse_v2 && batch <= 16u) {
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        } else {
            if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch))
                return false;
            if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                               d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                               cache_base, el.slot_bytes, batch,
                                               d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                               d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, stream_, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !blas_.is_sm61())) {
                return false;
            }
        }
        const bool use_sm61_q8 = blas_.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_, 0.0f, 0.0f, det);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        if (!det_flush()) return false;
        const uint32_t all_gpu_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
        stats_.expert_cache_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (verify_mode) stats_.decode_expert_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (tl_pending_moe_combine.owner == this && tl_pending_moe_combine.defer_combine) {
            tl_pending_moe_combine.has_gpu_mask = all_gpu_mask;
            tl_pending_moe_combine.has_cpu_mask = 0u;
            tl_pending_moe_combine.valid = true;
            return true;
        }
        return kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                               nullptr, all_gpu_mask, 0u, S::kHiddenSize, batch, stream_, err);
    }

    const bool use_device_plan = (!disable_dev_plan && !force_midround && verify_mode && !all_vram &&
                                  batch <= kMaxVerifyWindow && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
                                  free_slot_cursor_ >= n_slots && !device_expert_map_dirty_);
    const bool fused_router_plan = (fuse_v2 && use_device_plan && batch <= 16u);
    const bool use_gpu_q8_f16 = (cache_policy_v2_ && verify_mode && !all_vram &&
                                 d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                 cpu_pool_.moe_v2_enabled() && !(igpu_enabled_ && vk_igpu_.is_ready()));
    const uint32_t q8_ng = S::kHiddenSize >> 4;
    const size_t q8_even_bytes = static_cast<size_t>(batch) * q8_ng * 8u;
    const size_t q8_odd_off = q8_even_bytes;
    const size_t q8_bias_off = q8_even_bytes * 2u;
    const size_t q8_scale_off = q8_bias_off + static_cast<size_t>(batch) * q8_ng * sizeof(int32_t);
    const size_t q8_total_bytes = q8_scale_off + static_cast<size_t>(batch) * q8_ng * sizeof(float);
    const bool probe_gpu_arm = (!pre_moe_graphed && cache_policy_v2_ && verify_mode && !all_vram && !join_prof && !arm_probe_pending_ &&
                                ev_arm_start_ != nullptr && ev_arm_end_ != nullptr &&
                                (layer_idx == (static_cast<uint32_t>(rounds_since_prefill_) % S::kNumLayers)));
    const bool use_sm61_q8 = blas_.is_sm61();
    auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);

    // EXTENSA_Q8PKT_FOLD: the packet is already in h_b_q8_pkt_ (written by this layer's HC up/mix kernel on stream_,
    // complete once ev_router_ is), so neither the copy_stream_ quantize + D2H nor the stream_ fallback runs.
    const bool q8_folded = q8pkt_folded_ && !pre_moe_graphed && !all_vram && use_gpu_q8_f16;
    q8pkt_folded_ = false;
    const bool overlap_q8 = (!q8_folded && !pre_moe_graphed && overlap_q8_router_enabled() && !all_vram && use_gpu_q8_f16 &&
                             verify_mode && !join_prof && copy_stream_ != nullptr &&
                             ev_pre_h2d_ != nullptr && ev_pcie_dma_done_ != nullptr);
    // EXTENSA_Q8_STREAM=1 (opt-in): the overlapped quantize + D2H go to q8_stream_, so they never queue behind
    // promotion copies on copy_stream_. Off by default: live A/B step +1.4-1.9% at 1K-128K with the promo stream.
    static const bool q8_stream_on = []() {
        const char* e = std::getenv("EXTENSA_Q8_STREAM");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    const bool use_q8_stream = q8_stream_on && q8_stream_ != nullptr && ev_q8_done_ != nullptr;
    void* const q8s = use_q8_stream ? q8_stream_ : copy_stream_;
    void* const ev_q8 = use_q8_stream ? ev_q8_done_ : ev_pcie_dma_done_;
    const bool fuse_router_q8 = (!q8_folded && !pre_moe_graphed && !overlap_q8 && fused_router_plan && !all_vram &&
                                 use_gpu_q8_f16 && batch <= 8u && kernels::fuse_router_hc_enabled());
    const bool pack_router_d2h = (!pre_moe_graphed && !fuse_router_q8 && fused_router_plan && batch <= 8u);
    // EXTENSA_ROUTER_MIRROR=0: copy the packed router result to the mapped host buffer with its own kernel (as before).
    static const bool router_mirror_on = []() {
        const char* e = std::getenv("EXTENSA_ROUTER_MIRROR");
        return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
    }();
    const bool router_mirror = router_mirror_on && pack_router_d2h && d_pinned_map_ != nullptr && !fuse_router_q8;
    // EXTENSA_MOE_SKIP (opt-in, lossy; moe_skip.hpp): CPU-miss experts of this layer may be dropped or substituted.
    const bool skip_policy_on = moe_skip_.enabled() && verify_mode && !all_vram && batch <= kMaxVerifyWindow;
    const bool skip_sub_logits = skip_policy_on && moe_skip_.subst && d_skip_logits_ != nullptr && !pre_moe_graphed;

    if (!pre_moe_graphed) {
        // Wave 2 Raid 2: Overlap Q8 activation quantize + 20 KB D2H on copy_stream_ with router_gate + top8_plan!
        if (overlap_q8) {
            if (lg_capturing_) {
                // EXTENSA_LAYER_GRAPH: the q8 stream joins the capture as a forked branch (internal record).
                if (!cuda_event_record_internal(ev_pre_h2d_, stream_, err)) return false;
                lg_fork_stream_ = q8s;
            } else if (!cuda_event_record(ev_pre_h2d_, stream_, err)) {
                return false;
            }
            if (!cuda_stream_wait_event(q8s, ev_pre_h2d_, err)) return false;
            // EXTENSA_Q8_ZC=1 (opt-in): the quantize kernel writes the packet straight into the mapped pinned host
            // buffer, so no copy-engine D2H (~15 us on WDDM) sits before the CPU experts. The host reaches the CPU
            // dispatch ~20 us earlier per layer, but the round is slower (64K step +2.5% vs the D2H with graphs on;
            // the PCIe-writing kernel shares the GPU with the router and shared expert), so it stays off.
            static const bool q8_zc_on = []() {
                const char* e = std::getenv("EXTENSA_Q8_ZC");
                return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
            }();
            const bool q8_zc = (q8_zc_override_ >= 0 ? q8_zc_override_ == 1 : q8_zc_on) && d_pinned_map_ != nullptr;
            uint8_t* const q8_dst = q8_zc ? static_cast<uint8_t*>(pinned_dev(h_b_q8_pkt_)) : d_b_q8_pkt_;
            if (!kernels::quantize_f32_to_q8_16_interleaved(
                    d_b_mixed_,
                    reinterpret_cast<int8_t*>(q8_dst),
                    reinterpret_cast<int8_t*>(q8_dst + q8_odd_off),
                    reinterpret_cast<int32_t*>(q8_dst + q8_bias_off),
                    reinterpret_cast<float*>(q8_dst + q8_scale_off),
                    S::kHiddenSize, batch, q8s, err)) {
                return false;
            }
            if (!q8_zc) {
                if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, q8s, err)) return false;
            } else if (ops::debug_exact_check_enabled()) {
                // EXTENSA_EXACT_CHECK=1: the device-buffer quantize, compared word by word with the mapped packet.
                if (!kernels::quantize_f32_to_q8_16_interleaved(
                        d_b_mixed_,
                        reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                        reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                        reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                        reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                        S::kHiddenSize, batch, q8s, err)) {
                    return false;
                }
                ops::debug_cmp_words(d_b_q8_pkt_, q8_dst, static_cast<uint32_t>(q8_total_bytes / 4u), q8s);
            }
            if (!cuda_event_record(ev_q8, q8s, err)) return false;
        }
        // 1. Batched Router + top-8 (+ fused device route plan under EXTENSA_DECODE_FUSE_V2=1!) + ONE packed 512 B D2H!
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !use_sm61_q8) ? d_x_bf16_scratch_ : nullptr;
        // sm_61: router GEMV + top-8 + route plan in one launch (EXTENSA_ROUTER_FUSE=0 restores the two launches).
        bool router_fused = false;
        if (lw.router_gate_q6.blocks != nullptr && use_sm61_q8 && router_x_f16 == nullptr && fused_router_plan &&
            !fuse_router_q8) {
            if (!ops::router_q6_top8_plan_sm61(
                    lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts, cache_base, el.slot_bytes,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, d_g_pair_tok_, d_g_pair_w_,
                    d_num_unique_hits_, pack_router_d2h, router_mirror ? pinned_dev(h_b_ids_) : nullptr, stream_, err,
                    router_fused)) {
                return false;
            }
        }
        if (router_fused && ops::debug_exact_check_enabled()) {
            // EXTENSA_EXACT_CHECK=1: the two-launch path into shadow buffers; logits, ids (+ packed weights), weights
            // and the unique-hit count compared word by word (the plan lists' order is atomic-order dependent).
            static uint8_t* sh = nullptr;
            if (sh == nullptr) sh = static_cast<uint8_t*>(ops::debug_pool_alloc(64u << 10));
            if (sh != nullptr && batch <= 8u) {
                float* sh_logits = reinterpret_cast<float*>(sh);                  // 8 x 256 f32
                int32_t* sh_ids = reinterpret_cast<int32_t*>(sh + (8u << 10));    // 8 x 16 words
                float* sh_w = reinterpret_cast<float*>(sh + (9u << 10));          // 8 x 8 f32
                auto** sh_us = reinterpret_cast<const uint8_t**>(sh + (10u << 10));  // 256 ptrs
                uint32_t* sh_uo = reinterpret_cast<uint32_t*>(sh + (12u << 10));
                uint32_t* sh_uc = reinterpret_cast<uint32_t*>(sh + (13u << 10));
                uint32_t* sh_pt = reinterpret_cast<uint32_t*>(sh + (14u << 10));
                float* sh_pw = reinterpret_cast<float*>(sh + (15u << 10));
                uint32_t* sh_nu = reinterpret_cast<uint32_t*>(sh + (16u << 10));
                if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, sh_logits, batch, stream_, err)) return false;
                if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                        sh_logits, sh_ids, sh_w, d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                        cache_base, el.slot_bytes, batch, sh_us, sh_uo, sh_uc, sh_pt, sh_pw, sh_nu, stream_, err,
                        pack_router_d2h, nullptr)) {
                    return false;
                }
                ops::debug_cmp_words(sh_logits, d_b_small_a_, batch * S::kNumExperts, stream_);
                ops::debug_cmp_words(sh_ids, d_b_router_ids_, batch * S::kTopK * (pack_router_d2h ? 2u : 1u), stream_);
                ops::debug_cmp_words(sh_w, d_b_router_weights_, batch * S::kTopK, stream_);
                ops::debug_cmp_words(sh_nu, d_num_unique_hits_, 1u, stream_);
            }
        }
        if (router_fused) {
        } else if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, err, router_x_f16)) return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
                return false;
        }
        if (verify_mode) g_round_trace.kmark(layer_idx, 15, stream_);
        if (router_fused) {
        } else if (fuse_router_q8) {
            if (!kernels::moe_router_top8_gate_q8_plan_batch(
                    d_b_small_a_, d_b_mixed_, /*shared_expert_gate_bf16_dev=*/nullptr,
                    d_b_router_ids_, d_b_router_weights_, /*shared_gate_scalar_dev=*/nullptr,
                    S::kHiddenSize, batch, stream_, err,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_,
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                    reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                    reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                    /*out_mixed_f16_dev=*/nullptr)) {
                return false;
            }
        } else if (fused_router_plan) {
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err,
                    pack_router_d2h, router_mirror ? pinned_dev(h_b_ids_) : nullptr)) {
                return false;
            }
        } else {
            if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch)) {
                return false;
            }
        }
        if (verify_mode) g_round_trace.gpu_layer(g_round_trace.evR, layer_idx, 16u, stream_);
        if (router_mirror) {
            // top8_and_plan wrote the packed ids + weights to the mapped buffer itself.
        } else if (pack_router_d2h && d_pinned_map_ != nullptr) {
            if (!dflash2_kernels::copy_bytes_kernel(pinned_dev(h_b_ids_), d_b_router_ids_,
                                                    batch * S::kTopK * (sizeof(int32_t) + sizeof(float)), stream_, err)) {
                return false;
            }
        } else if (pack_router_d2h) {
            if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * (sizeof(int32_t) + sizeof(float)),
                                     stream_, err)) {
                return false;
            }
        } else {
            if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;
        }
        if (q8_folded) {
            if (ops::debug_exact_check_enabled()) {
                // EXTENSA_EXACT_CHECK=1: the skipped quantize into d_b_q8_pkt_, compared with the folded host packet.
                if (!kernels::quantize_f32_to_q8_16_interleaved(
                        d_b_mixed_,
                        reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                        reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                        reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                        reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                        S::kHiddenSize, batch, stream_, err)) {
                    return false;
                }
                ops::debug_cmp_words(d_b_q8_pkt_, pinned_dev(h_b_q8_pkt_), static_cast<uint32_t>(q8_total_bytes / 4u),
                                     stream_);
            }
        } else if (!all_vram && !overlap_q8) {
            if (use_gpu_q8_f16) {
                if (!fuse_router_q8) {
                    if (!kernels::quantize_f32_to_q8_16_interleaved(
                            d_b_mixed_,
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                            reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                            reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                            S::kHiddenSize, batch, stream_, err)) {
                        return false;
                    }
                }
                if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, stream_, err)) return false;
            } else {
                if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
            }
        }
        if (skip_sub_logits) {
            // EXTENSA_MOE_SKIP sub=1: router logits to mapped host memory for the substitute pick.
            if (!dflash2_kernels::copy_bytes_kernel(d_skip_logits_, d_b_small_a_,
                                                    static_cast<uint64_t>(batch) * S::kNumExperts * sizeof(float), stream_, err))
                return false;
        }
        if (!cuda_event_record(ev_router_, stream_, err)) return false;
        if (trf && layer_idx < 64u) { (void) cuda_event_record(g_split_trace.evA[layer_idx], stream_, err); g_split_trace.rec[layer_idx] = 1u; }
        if (verify_mode) g_round_trace.gpu_layer(g_round_trace.evA, layer_idx, 2u, stream_);
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_start_, stream_, err)) return false;
        }

        // 2. Batched Shared Expert (overlaps with router D2H & CPU classification!)
        if (use_device_plan && !fused_router_plan) {
            if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                               d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                               cache_base, el.slot_bytes, batch,
                                               d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                               d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
                return false;
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, stream_, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !blas_.is_sm61())) {
                return false;
            }
        }

        if (use_device_plan) {
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_, 0.0f, 0.0f, det);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true,
                    /*num_unique_dev=*/d_num_unique_hits_);
            }
            if (!ok_hits) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
            }
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
        }
        if (verify_mode && use_device_plan) g_round_trace.gpu_layer(g_round_trace.evH, layer_idx, 4u, stream_);
    }

    if (lg_capturing_ && !layer_graph_end_launch(err)) return false;
    if (verify_mode) g_round_trace.lm(layer_idx, 1);
    if (cpu_pool_.async_pending()) {
        (void) cuda_stream_query_ready(stream_);  // WDDM: submit the queued launches before the host joins the CPU job
        finish_cpu_async();
    }
    if (verify_mode) g_round_trace.lm(layer_idx, 2);
    const auto rt_w0 = g_round_trace.on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!cuda_event_sync(ev_router_, err)) return false;
    if (verify_mode) g_round_trace.lm(layer_idx, 3);
    if (verify_mode && g_round_trace.on()) {
        const double w = g_round_trace.since(rt_w0);
        g_round_trace.rw_us += w;
        if (layer_idx == 0u) g_round_trace.l0_rw_us = w;
    }
    const auto tr_rtr = trf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (pack_router_d2h) {
        std::memcpy(h_b_weights_, h_b_ids_ + static_cast<size_t>(batch) * S::kTopK,
                    static_cast<size_t>(batch) * S::kTopK * sizeof(float));
    }
    const auto t_rtr_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    FILE* const dtf = verify_mode ? g_det_trace.get() : nullptr;
    // EXTENSA_TAIL_GRAPH: from the routed-sum flush to the fused combine (ended in forward_chunk), the stream work of
    // this layer's MoE tail is captured; not with the diagnostics that read back or check inside it.
    auto tail_graph_begin = [&]() -> bool {
        if (!tg_on_ || !verify_mode || lg_capturing_ || dtf != nullptr || join_prof || cpu_check_mode_ != 0u ||
            igpu_enabled_)
            return true;
        return layer_graph_begin(kLgSlotTail, err);
    };
    if (dtf) {
        if (layer_idx == 0u) ++g_det_trace.call;
        uint64_t hx = 0, hb = 0;
        if (!det_hash_dev(d_b_mixed_, static_cast<size_t>(batch) * S::kHiddenSize * sizeof(float), hx, err)) return false;
        if (use_device_plan && !det_hash_dev(d_b_block_out_, static_cast<size_t>(batch) * S::kHiddenSize * sizeof(float), hb, err))
            return false;
        std::fprintf(dtf, "R %llu %u map %016llx all %016llx\n", static_cast<unsigned long long>(g_det_trace.call), layer_idx,
                     static_cast<unsigned long long>(det_fnv(expert_to_slot_.data() + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                                             S::kNumExperts * sizeof(int32_t))),
                     static_cast<unsigned long long>(layer_idx == 0u ? det_fnv(slot_to_expert_.data(), slot_to_expert_.size() * sizeof(int32_t)) : 0ull));
        // (with EXTENSA_MOE_DET the hits sit in the accumulator until the flush, so "hits" is the zeroed buffer)
        std::fprintf(dtf, "E %llu %u %u x %016llx ids %016llx w %016llx hits %016llx\n",
                     static_cast<unsigned long long>(g_det_trace.call), layer_idx, batch,
                     static_cast<unsigned long long>(hx),
                     static_cast<unsigned long long>(det_fnv(h_b_ids_, static_cast<size_t>(batch) * S::kTopK * sizeof(int32_t))),
                     static_cast<unsigned long long>(det_fnv(h_b_weights_, static_cast<size_t>(batch) * S::kTopK * sizeof(float))),
                     static_cast<unsigned long long>(hb));
    }

    // Drain completed inter-round and legacy ring promotions (when not frozen by use_device_plan)
    if (!use_device_plan) {
        if (!drain_round_promotions(/*blocking=*/false, err)) return false;
        for (auto& ps : promo_ring_) {
            if (ps.active && cuda_event_query_ready(ps.ev_done)) {
                if (ps.vram_slot < active_expert_slots_) {
                    slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                    expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                    heap_push(ps.vram_slot);
                    device_expert_map_dirty_ = true;
                }
                ps.active = false;
            }
        }
    }

    // 3. Group BOTH VRAM hits (GPU) AND host misses (CPU) by unique expert ID using zero-heap stack arrays!
    uint8_t tok_has_miss[kMaxPrefillBatch]{};
    uint32_t tok_n_hit[kMaxPrefillBatch]{};
    int32_t layer_used_slots[kMaxPrefillBatch * S::kTopK]{};
    uint32_t n_used_slots = 0;

    uint32_t hit_tok[S::kNumExperts][kMaxPrefillBatch];
    float hit_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t hit_cnt[S::kNumExperts]{};
    uint32_t active_hit_exps[S::kNumExperts];
    uint32_t num_unique_hits = 0;

    uint32_t miss_tok[S::kNumExperts][kMaxPrefillBatch];
    float miss_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t miss_cnt[S::kNumExperts]{};
    uint32_t active_miss_exps[S::kNumExperts];
    uint32_t num_unique_misses = 0;

    // Stage 4 C1 + Phase 3: O(1) lazy global LRFU decay (stable 0.996 in steady state; gentle 0.990
    // ONLY during severe cold spikes so core hot experts are never eroded on T>0 workloads!).
    if (layer_idx == 0) {
        if (round_log_has_pending_) {
            apply_deferred_round_bookkeeping();
        }
        if (verify_mode) {
            round_decode_hits_ = 0;
            round_decode_misses_ = 0;
        }
        ++lrfu_step_counter_;
        const bool cold_spike = (verify_mode && (decode_miss_ema_ >= 0.42f ||
                                                 (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f)));
        // Fast decay with few active expert slots (see lrfu_fast_decay_max_slots), else 0.996 / 0.990.
        static const double kFastSteady = lrfu_decay_from_env("EXTENSA_LRFU_DECAY", 0.97);
        static const double kFastSpike = lrfu_decay_from_env("EXTENSA_LRFU_SPIKE_DECAY", 0.97);
        const bool fast_decay = (active_expert_slots_ < lrfu_fast_decay_max_slots());
        const double decay = fast_decay ? (cold_spike ? kFastSpike : kFastSteady) : (cold_spike ? 0.990 : 0.996);
        lrfu_inv_decay_ /= decay;
        maybe_rescale_lrfu();
    }

    uint32_t layer_hit_pairs = 0;
    uint32_t layer_miss_pairs = 0;
    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        uint32_t n_miss = 0;
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_b_ids_[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += 1.0;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                const uint8_t c = hit_cnt[e];
                if (c == 0) {
                    active_hit_exps[num_unique_hits++] = e;
                    layer_used_slots[n_used_slots++] = slot;
                }
                if (!use_device_plan) {
                    hit_tok[e][c] = t;
                    hit_w[e][c] = h_b_weights_[t * S::kTopK + k];
                }
                hit_cnt[e] = c + 1u;
                ++n_hit;
                ++layer_hit_pairs;
                ++stats_.expert_cache_hits;
                if (verify_mode) ++stats_.decode_expert_hits;
            } else {
                const uint8_t c = miss_cnt[e];
                if (c == 0) active_miss_exps[num_unique_misses++] = e;
                miss_tok[e][c] = t;
                miss_w[e][c] = h_b_weights_[t * S::kTopK + k];
                miss_cnt[e] = c + 1u;
                ++n_miss;
                ++layer_miss_pairs;
                ++stats_.expert_cache_misses;
                if (verify_mode) ++stats_.decode_expert_misses;
            }
        }
        tok_n_hit[t] = n_hit;
        tok_has_miss[t] = n_miss > 0 ? 1 : 0;
    }
    if (verify_mode) {
        round_decode_hits_ += layer_hit_pairs;
        round_decode_misses_ += layer_miss_pairs;
    }
    // EXTENSA_MOE_SKIP: choose the dropped CPU-miss experts (never VRAM hits or PCIe-split misses), optional VRAM-resident
    // substitutes, and the per-token renormalisation. Off by default: skip_any stays false and nothing below changes.
    uint8_t skip_exp[S::kNumExperts];
    float skip_scale[kMaxVerifyWindow];
    bool skip_any = false;
    bool skip_scale_any = false;
    uint32_t sub_u = 0u;
    uint32_t sub_exps[kMaxVerifyWindow * S::kTopK];
    uint8_t sub_cnt[S::kNumExperts];
    uint32_t sub_tok[S::kNumExperts][kMaxVerifyWindow];
    float sub_w[S::kNumExperts][kMaxVerifyWindow];
    if (skip_policy_on && num_unique_misses > 0u) {
        uint8_t cpu_cand[S::kNumExperts]{};
        const bool can_split = (decode_pcie_min_cnt_ > 0u && d_decode_pcie_stage_ != nullptr && d_p_unique_slots_ != nullptr &&
                                cache_base != nullptr && host_base != nullptr);
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint64_t eo = static_cast<uint64_t>(gid) * el.slot_bytes;
            const bool to_pcie = can_split && !w_->is_expert_cpu_only(gid) &&
                                 should_pcie_split_decode_miss(miss_cnt[e], decode_pcie_min_cnt_,
                                                               w_->pinned_experts.is_range_fully_pinned(eo, el.slot_bytes),
                                                               /*has_target_slot=*/true);
            cpu_cand[e] = to_pcie ? 0u : 1u;
        }
        uint8_t drop_pair[kMaxVerifyWindow * S::kTopK];
        float drop_w[kMaxVerifyWindow];
        const uint32_t nd = moe_skip_decide(moe_skip_, batch, h_b_ids_, h_b_weights_, cpu_cand, drop_pair, drop_w, skip_exp);
        if (nd > 0u) {
            skip_any = true;
            stats_.skip_dropped_experts += nd;
            float add_w[kMaxVerifyWindow]{};
            if (moe_skip_.subst && skip_sub_logits) {
                std::memset(sub_cnt, 0, sizeof(sub_cnt));
                uint8_t resident[S::kNumExperts];
                for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                    const int32_t sl = expert_to_slot_[layer_idx * S::kNumExperts + e];
                    resident[e] = (sl >= 0 && static_cast<uint32_t>(sl) < n_slots) ? 1u : 0u;
                }
                for (uint32_t t = 0; t < batch; ++t) {
                    uint32_t n_want = 0u;
                    for (uint32_t k = 0; k < S::kTopK; ++k) n_want += drop_pair[t * S::kTopK + k];
                    if (n_want == 0u) continue;
                    int32_t ids_s[S::kTopK];
                    float ws[S::kTopK];
                    const uint32_t got = moe_skip_pick_subst(h_skip_logits_ + static_cast<size_t>(t) * S::kNumExperts,
                                                             h_b_ids_ + t * S::kTopK, resident, n_want,
                                                             moe_skip_.subst_depth, ids_s, ws);
                    for (uint32_t j = 0; j < got; ++j) {
                        const uint32_t e = static_cast<uint32_t>(ids_s[j]);
                        if (sub_cnt[e] == 0u) sub_exps[sub_u++] = e;
                        sub_tok[e][sub_cnt[e]] = t;
                        sub_w[e][sub_cnt[e]] = ws[j];
                        ++sub_cnt[e];
                        add_w[t] += ws[j];
                        ++stats_.skip_subst_pairs;
                    }
                }
            }
            for (uint32_t t = 0; t < batch; ++t) {
                for (uint32_t k = 0; k < S::kTopK; ++k) stats_.skip_dropped_pairs += drop_pair[t * S::kTopK + k];
                const float kept = 1.0f - drop_w[t] + add_w[t];
                skip_scale[t] = (moe_skip_.renorm && (drop_w[t] > 0.0f || add_w[t] > 0.0f) && kept > 1e-6f) ? 1.0f / kept
                                                                                                             : 1.0f;
                if (skip_scale[t] != 1.0f) skip_scale_any = true;
            }
        }
    }
    if (verify_mode && batch <= LookaheadTrace::kMaxB && g_la_trace.on() && g_la_trace.d_attn != nullptr) {
        // EXTENSA_LOOKAHEAD_TRACE: score the lookahead predictors on this layer's inputs (diagnostic only).
        using LT = LookaheadTrace;
        if (layer_idx == 0u) ++g_la_trace.round;
        const float* xa = g_la_trace.d_attn + static_cast<size_t>(layer_idx) * LT::kMaxB * S::kHiddenSize;
        const float* px[LT::kNumPred] = {xa, xa, d_b_mixed_, d_b_mixed_};
        const uint32_t pd[LT::kNumPred] = {0u, 1u, 1u, 2u};
        for (uint32_t p = 0; p < LT::kNumPred; ++p) {
            const uint32_t tl = layer_idx + pd[p];
            if (tl >= S::kNumLayers) continue;
            const auto& tw = w_->layers[tl];
            float* out = g_la_trace.d_logits + static_cast<size_t>(p) * LT::kMaxB * S::kNumExperts;
            if (tw.router_gate_q6.blocks != nullptr) {
                if (!ops::gemv_q6_batch(tw.router_gate_q6, px[p], out, batch, stream_, err)) return false;
            } else {
                if (!ops::gemv_bf16_batch(tw.router_gate, px[p], out, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
                    return false;
            }
        }
        if (!cuda_stream_sync(stream_, err)) return false;
        if (!cuda_copy_d2h(g_la_trace.h_logits.data(), g_la_trace.d_logits,
                           static_cast<uint64_t>(LT::kNumPred) * LT::kMaxB * S::kNumExperts * sizeof(float), err))
            return false;
        uint8_t rec[16u + LT::kMaxB * 16u + LT::kNumPred * LT::kMaxB * LT::kTop * 2u];
        uint32_t hdr[4] = {g_la_trace.round, layer_idx, batch, static_cast<uint32_t>(rounds_since_prefill_)};
        std::memcpy(rec, hdr, sizeof(hdr));
        size_t n = 16u;
        for (uint32_t t = 0; t < batch; ++t) {
            for (uint32_t k = 0; k < S::kTopK; ++k) rec[n++] = static_cast<uint8_t>(h_b_ids_[t * S::kTopK + k]);
            for (uint32_t k = 0; k < S::kTopK; ++k)
                rec[n++] = expert_to_slot_[layer_idx * S::kNumExperts + static_cast<uint32_t>(h_b_ids_[t * S::kTopK + k])] >= 0
                               ? 1u : 0u;
        }
        for (uint32_t p = 0; p < LT::kNumPred; ++p) {
            const uint32_t tl = layer_idx + pd[p];
            for (uint32_t t = 0; t < batch; ++t) {
                if (tl >= S::kNumLayers) {
                    for (uint32_t k = 0; k < 2u * LT::kTop; ++k) rec[n++] = 0xFFu;
                    continue;
                }
                const float* lg = g_la_trace.h_logits.data() + (static_cast<size_t>(p) * LT::kMaxB + t) * S::kNumExperts;
                uint32_t idx[S::kNumExperts];
                for (uint32_t e = 0; e < S::kNumExperts; ++e) idx[e] = e;
                std::partial_sort(idx, idx + LT::kTop, idx + S::kNumExperts,
                                  [lg](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
                for (uint32_t k = 0; k < LT::kTop; ++k) rec[n++] = static_cast<uint8_t>(idx[k]);
                for (uint32_t k = 0; k < LT::kTop; ++k) rec[n++] = expert_to_slot_[tl * S::kNumExperts + idx[k]] >= 0 ? 1u : 0u;
            }
        }
        std::fwrite(rec, 1, n, g_la_trace.f);
        if (layer_idx + 1u == S::kNumLayers) std::fflush(g_la_trace.f);
    }
    // --expert-store mmap: queue async readahead for cold missed slots up front (overlaps with GPU hits);
    // B5 mincore gate skips redundant page-table walks on page-cache-hot misses.
    if (w_->pinned_experts.is_file_backed()) {
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            w_->pinned_experts.advise_willneed_if_cold(
                static_cast<uint64_t>(layer_idx * S::kNumExperts + active_miss_exps[u]) * el.slot_bytes,
                el.slot_bytes);
        }
    }

    // Launch grouped GPU hits IMMEDIATELY (skipped when Stage 5B device moe_plan already launched them!)
    uint32_t total_hit_pairs = 0;
    if (!use_device_plan) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            h_g_unique_slots_[u] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_g_unique_off_[u] = total_hit_pairs;
            const uint32_t cnt = hit_cnt[e];
            h_g_unique_cnt_[u] = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_g_pair_tok_[total_hit_pairs] = hit_tok[e][i];
                h_g_pair_w_[total_hit_pairs] = hit_w[e][i];
                ++total_hit_pairs;
            }
        }

        if (num_unique_hits > 0) {
            // Single contiguous 6 KB H2D copy for all 5 grouped metadata arrays (replaces 5 separate CUDA calls!)
            if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, 6144u, stream_, err)) return false;
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false, nullptr, 0.0f, 0.0f, det);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_hits) {
                return false;
            }
        }
        if (verify_mode) g_round_trace.gpu_layer(g_round_trace.evH, layer_idx, 4u, stream_);
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
        }
    } else if (join_prof) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) total_hit_pairs += hit_cnt[active_hit_exps[u]];
    }
    if (probe_gpu_arm) {
        arm_probe_hits_ = num_unique_hits;
        arm_probe_pending_ = true;
    }

    // 4. Phase 4 Selective Multi-Token PCIe Miss-Splitting + Promote-in-Place + Concurrent AVX-VNNI CPU!
    //    LPT-sort misses by descending token count: route high-multiplicity pinned misses (cnt >= threshold)
    //    ONCE over copy_stream_ to a promote-in-place victim slot or staging buffer on Blackwell, while
    //    cpu_pool_ crunches cnt < threshold (or unpinned) misses concurrently!
    double layer_cpu_compute_ms = 0.0;
    uint32_t total_miss_pairs_prof = 0;
    uint8_t tok_has_pcie_miss[kMaxPrefillBatch]{};
    uint8_t tok_has_cpu_miss[kMaxPrefillBatch]{};
    if (overlap_q8) {
        if (num_unique_misses > 0) {
            const auto rt_q0 = g_round_trace.on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!cuda_event_sync(ev_q8, err)) return false;
            if (g_round_trace.on()) g_round_trace.q8w_us += g_round_trace.since(rt_q0);
        } else {
            if (!cuda_stream_wait_event(stream_, ev_q8, err)) return false;
        }
    }
    if (num_unique_misses > 0) {
        if (num_unique_misses > 1u) {
            std::sort(active_miss_exps, active_miss_exps + num_unique_misses, [&](uint32_t a, uint32_t b) {
                return miss_cnt[a] > miss_cnt[b];
            });
        }

        static const bool reuse_gate_enabled = []() {
            const char* env = std::getenv("EXTENSA_CACHE_REUSE_GATE");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const bool can_pcie_split = (verify_mode && !all_vram && decode_pcie_min_cnt_ > 0u &&
                                     d_decode_pcie_stage_ != nullptr && d_p_unique_slots_ != nullptr &&
                                     cache_base != nullptr && host_base != nullptr);
        const bool severe_spike_now =
            (decode_miss_ema_ >= 0.42f || (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
        const float inplace_hyst = reuse_gate_enabled ? (severe_spike_now ? 1.06f : 1.15f)
                                                      : (severe_spike_now ? 1.02f : 1.05f);
        const bool gpu_out_zeroed = (use_device_plan || num_unique_hits > 0u);

        uint32_t u_pcie = 0u;
        uint32_t stage_used = 0u;
        uint32_t total_pcie_pairs = 0u;
        PinnedArena::H2DBatchCopy pcie_copies[kMaxDecodePciePerLayer];

        const uint8_t* m_slots[S::kNumExperts];
        uint32_t m_off[S::kNumExperts];
        uint32_t m_cnt[S::kNumExperts];
        uint32_t m_ptok[kMaxPrefillBatch * S::kTopK];
        float m_pw[kMaxPrefillBatch * S::kTopK];
        uint32_t u_cpu_total = 0u;
        uint32_t total_cpu_pairs = 0u;

        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            if (skip_any && skip_exp[e] != 0u) continue;  // EXTENSA_MOE_SKIP: dropped
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint32_t cnt = miss_cnt[e];
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            const uint8_t* src_host = host_base + exp_off;
            total_miss_pairs_prof += cnt;

            const bool exp_pinned = can_pcie_split && !w_->is_expert_cpu_only(gid) &&
                                    w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes);
            uint8_t* pcie_dst = nullptr;
            if (can_pcie_split && !w_->is_expert_cpu_only(gid) && u_pcie < kMaxDecodePciePerLayer &&
                should_pcie_split_decode_miss(cnt, decode_pcie_min_cnt_, exp_pinned, /*has_target_slot=*/true)) {
                // Promote-in-place first: if this multi-token miss qualifies for VRAM promotion, DMA straight into
                // a race-free victim slot (empty or earlier layer < layer_idx) to eliminate a second PCIe copy!
                if (n_slots >= S::kTopK && !force_midround && !freeze_residency_ && promo_queued_bit_[gid] == 0) {
                    const float proj_sc =
                        expert_lrfu_[gid] + static_cast<float>(static_cast<double>(cnt) * lrfu_inv_decay_);
                    const int32_t victim = try_claim_inplace_victim(layer_idx, proj_sc, inplace_hyst);
                    if (victim >= 0) {
                        pcie_dst = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                        promo_queued_bit_[gid] = 1;
                        in_place_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
                        ++stats_.decode_pcie_inplace_promos;
                    }
                }
                if (pcie_dst == nullptr && stage_used < decode_pcie_stage_slots_) {
                    pcie_dst = d_decode_pcie_stage_ + static_cast<uint64_t>(stage_used++) * el.slot_bytes;
                }
            }

            if (pcie_dst != nullptr) {
                pcie_copies[u_pcie] = PinnedArena::H2DBatchCopy{pcie_dst, exp_off, el.slot_bytes};
                h_p_unique_slots_[u_pcie] = pcie_dst;
                h_p_unique_off_[u_pcie] = total_pcie_pairs;
                h_p_unique_cnt_[u_pcie] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    h_p_pair_tok_[total_pcie_pairs] = tok;
                    h_p_pair_w_[total_pcie_pairs] = miss_w[e][i];
                    tok_has_pcie_miss[tok] = 1u;
                    ++total_pcie_pairs;
                }
                ++u_pcie;
                ++stats_.decode_pcie_split_experts;
            } else {
                if (verify_mode && g_round_trace.on() && exp_off >= w_->pinned_experts.pinned_bytes()) {
                    ++g_round_trace.utail;
                }
                m_slots[u_cpu_total] = src_host;
                m_off[u_cpu_total] = total_cpu_pairs;
                m_cnt[u_cpu_total] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    m_ptok[total_cpu_pairs] = tok;
                    m_pw[total_cpu_pairs] = skip_scale_any ? miss_w[e][i] * skip_scale[tok] : miss_w[e][i];
                    tok_has_cpu_miss[tok] = 1u;
                    ++total_cpu_pairs;
                }
                ++u_cpu_total;
            }
        }

        if (verify_mode) stats_.decode_cpu_experts += u_cpu_total;
        // EXTENSA_MOE_SKIP sub=1: substitute experts (VRAM-resident) join the PCIe-split launch after its copies.
        uint32_t u_sub = 0u;
        for (uint32_t j = 0; j < sub_u; ++j) {
            const uint32_t e = sub_exps[j];
            const int32_t sl = expert_to_slot_[layer_idx * S::kNumExperts + e];
            if (sl < 0) continue;
            const uint32_t ui = u_pcie + u_sub;
            h_p_unique_slots_[ui] = cache_base + static_cast<uint64_t>(sl) * el.slot_bytes;
            h_p_unique_off_[ui] = total_pcie_pairs;
            h_p_unique_cnt_[ui] = sub_cnt[e];
            for (uint32_t i = 0; i < sub_cnt[e]; ++i) {
                const uint32_t tok = sub_tok[e][i];
                h_p_pair_tok_[total_pcie_pairs] = tok;
                h_p_pair_w_[total_pcie_pairs] = sub_w[e][i];
                tok_has_pcie_miss[tok] = 1u;
                ++total_pcie_pairs;
            }
            ++u_sub;
        }
        // Async CPU experts start before the PCIe-split launches below (their host API calls are then off the CPU
        // job's critical path). Same job and GPU-side order as starting it in the CPU block.
        bool cpu_async_layer = false;
        if (u_cpu_total > 0u && (u_pcie + u_sub) > 0u && use_gpu_q8_f16 && verify_mode && cpu_async_ && cpu_check_mode_ == 0u &&
            !join_prof && d_pinned_map_ != nullptr && h_cpu_done_flag_ != nullptr &&
            !(igpu_enabled_ && vk_igpu_.is_ready() && u_cpu_total >= igpu_min_u_ && batch <= ops::VkIgpuNvfp4::kMaxBatch)) {
            g_round_trace.lm(layer_idx, 4);
            g_round_trace.cpu_layer = layer_idx;
            cpu_async_layer = cpu_pool_.start_grouped_misses_q8_f16_async(
                m_slots, m_off, m_cnt, u_cpu_total, m_ptok, m_pw,
                reinterpret_cast<const int8_t*>(h_b_q8_pkt_),
                reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off),
                reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off),
                reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off),
                h_b_cpu_out_, h_b_cpu_out_f16_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, h_cpu_done_flag_, cpu_async_seq_ + 1u);
            if (cpu_async_layer) ++cpu_async_seq_;
        }
        // Launch PCIe-split GPU misses IMMEDIATELY on stream_ (batched DMA on copy_stream_ overlaps Blackwell compute with cpu_pool_!)
        if (u_pcie + u_sub > 0u) {
            if (u_pcie > 0u) {
                if (!w_->pinned_experts.copy_h2d_batch_async(pcie_copies, u_pcie, copy_stream_, err)) return false;
                if (!cuda_event_record(ev_pcie_dma_done_, copy_stream_, err)) return false;
            }
            if (!cuda_copy_h2d_async(d_p_unique_slots_, h_p_unique_slots_, 6144u, stream_, err)) return false;
            if (u_pcie > 0u) {
                if (!cuda_stream_wait_event(stream_, ev_pcie_dma_done_, err)) return false;
            }
            bool ok_pcie = false;
            if (use_sm61_q8) {
                ok_pcie = ops::nvfp4_experts_batch_grouped_q8(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie + u_sub,
                    d_p_pair_tok_, d_p_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_q8_ready=*/gpu_out_zeroed, nullptr, 0.0f, 0.0f, det);
            } else {
                ok_pcie = ops::nvfp4_experts_batch_grouped(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie + u_sub,
                    d_p_pair_tok_, d_p_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_pcie) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
            }
            if (probe_gpu_arm) {
                if (!cuda_event_record(ev_arm_end_, stream_, err)) return false;
            }
        }

        if (!tail_graph_begin()) return false;
        if (!det_flush()) return false;
        if (skip_scale_any) {
            // EXTENSA_MOE_SKIP renormalisation of the GPU part (hits + PCIe split + substitutes); CPU weights are prescaled.
            if (!dflash2_kernels::scale_rows16(d_b_block_out_, S::kHiddenSize, skip_scale, batch, stream_, err)) return false;
        }
        tr_u_pcie = u_pcie;
        if (trf && layer_idx < 64u) { (void) cuda_event_record(g_split_trace.evB[layer_idx], stream_, err); g_split_trace.rec[layer_idx] |= 2u; tr_b_done = true; }
        // Concurrently compute remaining cnt < threshold (or unpinned) misses on AVX-VNNI CPU pool!
        if (u_cpu_total > 0u) {
            const auto t_cpu0 = std::chrono::steady_clock::now();
            bool igpu_dispatched = false;
            uint32_t u_igpu = 0u;
            if (!cpu_async_layer && igpu_enabled_ && vk_igpu_.is_ready() && u_cpu_total >= igpu_min_u_ &&
                batch <= ops::VkIgpuNvfp4::kMaxBatch) {
                if (igpu_frac_ >= 0.99f) {
                    u_igpu = std::min<uint32_t>(u_cpu_total, ops::VkIgpuNvfp4::kMaxUnique);
                } else {
                    u_igpu = std::clamp<uint32_t>(
                        static_cast<uint32_t>(std::lround(static_cast<float>(u_cpu_total) * igpu_frac_)),
                        1u, std::min<uint32_t>(u_cpu_total - 1u, ops::VkIgpuNvfp4::kMaxUnique));
                }
                igpu_dispatched = vk_igpu_.submit_grouped_misses(
                    m_slots, m_off, m_cnt, u_igpu, m_ptok, m_pw, h_b_mixed_, batch);
                if (!igpu_dispatched) u_igpu = 0u;
            }
            const uint32_t u_cpu = u_cpu_total - u_igpu;
            if (u_cpu > 0u) {
                if (!cpu_async_layer && use_gpu_q8_f16 && !igpu_dispatched && verify_mode && cpu_async_ && cpu_check_mode_ == 0u &&
                    !join_prof && d_pinned_map_ != nullptr && h_cpu_done_flag_ != nullptr) {
                    g_round_trace.lm(layer_idx, 4);
                    g_round_trace.cpu_layer = layer_idx;
                    cpu_async_layer = cpu_pool_.start_grouped_misses_q8_f16_async(
                        m_slots, m_off, m_cnt, u_cpu, m_ptok, m_pw,
                        reinterpret_cast<const int8_t*>(h_b_q8_pkt_),
                        reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off),
                        reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off),
                        reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off),
                        h_b_cpu_out_, h_b_cpu_out_f16_,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off, h_cpu_done_flag_, cpu_async_seq_ + 1u);
                    if (cpu_async_layer) ++cpu_async_seq_;
                }
                if (cpu_async_layer) {
                    // started; the copy kernel below waits for the done flag
                } else if (use_gpu_q8_f16 && !igpu_dispatched) {
                    cpu_pool_.run_grouped_misses_q8_f16(
                        m_slots, m_off, m_cnt, u_cpu, m_ptok, m_pw,
                        reinterpret_cast<const int8_t*>(h_b_q8_pkt_),
                        reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off),
                        reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off),
                        reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off),
                        h_b_cpu_out_, h_b_cpu_out_f16_,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off,
                        join_prof ? &stats_.cpu_prof : nullptr);
                } else {
                    cpu_pool_.run_grouped_misses(m_slots + u_igpu, m_off + u_igpu, m_cnt + u_igpu, u_cpu, m_ptok, m_pw,
                                                 h_b_mixed_, h_b_cpu_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                 el.gate_data_off, el.gate_scale_off,
                                                 el.up_data_off, el.up_scale_off,
                                                 el.down_data_off, el.down_scale_off,
                                                 el.meta_off,
                                                 join_prof ? &stats_.cpu_prof : nullptr);
                }
            }
            if (cpu_check_mode_ != 0u && u_cpu > 0u && !igpu_dispatched &&
                !cpu_check_batch(m_slots, m_off, m_cnt, u_cpu, m_ptok, m_pw, batch, use_gpu_q8_f16, err)) {
                return false;
            }
            if (igpu_dispatched) {
                vk_igpu_.wait_and_accum(h_b_cpu_out_, batch, S::kHiddenSize, /*overwrite=*/(u_cpu == 0u));
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
            layer_cpu_compute_ms = cpu_ms;
            tr_cpu_us = cpu_ms * 1000.0;
            if (trf) tr_pre_us = std::chrono::duration<double, std::micro>(t_cpu0 - tr_rtr).count();
            stats_.miss_h2d_ms += cpu_ms;
            if (verify_mode && g_round_trace.on()) {
                g_round_trace.gpu_layer(g_round_trace.evP, layer_idx, 8u, stream_);
                g_round_trace.cpu_us += cpu_ms * 1000.0;
                g_round_trace.umiss += u_cpu_total;
                g_round_trace.lmiss += 1u;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            }
            if (cpu_async_layer) {
                if (!dflash2_kernels::copy_bytes_after_flag_kernel(
                        d_b_tmp8192_, pinned_dev(h_b_cpu_out_f16_), batch * S::kHiddenSize * sizeof(uint16_t),
                        static_cast<volatile uint32_t*>(pinned_dev(const_cast<uint32_t*>(h_cpu_done_flag_))),
                        cpu_async_seq_, stream_, err))
                    return false;
            } else if (use_gpu_q8_f16 && !igpu_dispatched && d_pinned_map_ != nullptr) {
                if (!dflash2_kernels::copy_bytes_kernel(d_b_tmp8192_, pinned_dev(h_b_cpu_out_f16_),
                                                        batch * S::kHiddenSize * sizeof(uint16_t), stream_, err))
                    return false;
            } else if (use_gpu_q8_f16 && !igpu_dispatched) {
                if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_f16_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err))
                    return false;
            } else {
                if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), stream_, err))
                    return false;
            }
            if (verify_mode) g_round_trace.gpu_layer(g_round_trace.evQ, layer_idx, 32u, stream_);
        } else if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    } else {
        if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    }
    const auto t_cpu_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (verify_mode && layer_idx < 64u && (g_round_trace.rec[layer_idx] & 8u) == 0u) {
        g_round_trace.gpu_layer(g_round_trace.evP, layer_idx, 8u, stream_);
    }
    if (trf && layer_idx < 64u) {
        if (!tr_b_done) { (void) cuda_event_record(g_split_trace.evB[layer_idx], stream_, err); g_split_trace.rec[layer_idx] |= 2u; }
        (void) cuda_event_record(g_split_trace.evC[layer_idx], stream_, err);
        g_split_trace.rec[layer_idx] |= 4u;
        const auto tr_end = std::chrono::steady_clock::now();
        std::fprintf(trf, "L %llu %u %u %.1f %.1f %.1f %.1f %u %u H", static_cast<unsigned long long>(g_split_trace.round), layer_idx, batch,
                     g_split_trace.us(tr_entry), std::chrono::duration<double, std::micro>(tr_rtr - tr_entry).count(), tr_cpu_us,
                     std::chrono::duration<double, std::micro>(tr_end - tr_rtr).count(), tr_u_pcie,
                     static_cast<unsigned>(stats_.round_promos_launched));
        {
            uint32_t n_unpinned = 0u;
            for (uint32_t u = 0; u < num_unique_misses; ++u) {
                const uint64_t eo = static_cast<uint64_t>(layer_idx * S::kNumExperts + active_miss_exps[u]) * el.slot_bytes;
                if (!w_->pinned_experts.is_range_fully_pinned(eo, el.slot_bytes)) ++n_unpinned;
            }
            std::fprintf(trf, " U %u P %.1f", n_unpinned, tr_pre_us);
        }
        for (uint32_t u = 0; u < num_unique_hits; ++u) std::fprintf(trf, " %u:%u", active_hit_exps[u], static_cast<unsigned>(hit_cnt[active_hit_exps[u]]));
        std::fprintf(trf, " M");
        for (uint32_t u = 0; u < num_unique_misses; ++u) std::fprintf(trf, " %u:%u", active_miss_exps[u], static_cast<unsigned>(miss_cnt[active_miss_exps[u]]));
        std::fprintf(trf, "\n");
    }

    // Stage 4 C1+C3+C4 / B7: Under EXTENSA_CACHE_POLICY_V2=1, defer heap_update() and promo_queue_ scanning
    // out of the per-layer join bubble into a flat L1-resident 40x128 RoundLayerLog flushed during idle-DDR5!
    const bool defer_bookkeeping = (cache_policy_v2_ && verify_mode && !force_midround && !all_vram);
    if (defer_bookkeeping) {
        auto& log = round_layer_log_[layer_idx];
        log.valid = 1u;
        log.cpu_compute_ms = static_cast<float>(layer_cpu_compute_ms);
        const uint32_t nh = std::min<uint32_t>(num_unique_hits, kRoundLogMaxEntries);
        log.n_hits = static_cast<uint8_t>(nh);
        for (uint32_t u = 0u; u < nh; ++u) {
            const uint32_t e = active_hit_exps[u];
            log.hit_exp[u] = static_cast<uint8_t>(e);
            log.hit_cnt[u] = hit_cnt[e];
        }
        const uint32_t nm = std::min<uint32_t>(num_unique_misses, kRoundLogMaxEntries);
        log.n_misses = static_cast<uint8_t>(nm);
        for (uint32_t u = 0u; u < nm; ++u) {
            const uint32_t e = active_miss_exps[u];
            log.miss_exp[u] = static_cast<uint8_t>(e);
            log.miss_cnt[u] = miss_cnt[e];
        }
        round_log_has_pending_ = true;
    } else {
        const double est_gpu_ms = 0.023 + 0.00644 * static_cast<double>(num_unique_hits);
        const double exp_mult = (num_unique_misses > 0 && layer_cpu_compute_ms > est_gpu_ms) ? 1.25 : 1.00;
        const double scale = exp_mult * lrfu_inv_decay_;
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(hit_cnt[e]) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) heap_update(static_cast<uint32_t>(slot));
        }
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(miss_cnt[e]) * scale);
        }
    }

    // 5. Fuse GPU hits + PCIe-split GPU misses + CPU misses + gated shared expert for ALL tokens in ONE launch
    //    (or defer directly into forward_chunk()'s fused moe_combine_post_residual_rmsnorm under EXTENSA_DECODE_FUSE_V2=1!).
    (void) tok_has_miss;
    uint32_t has_gpu_mask = 0u;
    uint32_t has_cpu_mask = 0u;
    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0 || tok_has_pcie_miss[t] != 0u) has_gpu_mask |= (1u << t);
        if (tok_has_cpu_miss[t] != 0u) has_cpu_mask |= (1u << t);
    }
    const bool cpu_ret_f16 = (has_cpu_mask != 0u && use_gpu_q8_f16);
    // EXTENSA_LAYER_GRAPH_TAIL=1 (opt-in): the routed-sum flush and the fused combine are the first nodes of the next
    // layer's graph (same stream order). Not when a gated promotion copy (copy-stream wait on stream_) follows the
    // combine. Off by default: the combine then reaches the GPU only with the next graph (16K profile: GPU idle on
    // the host 0.22 -> 0.68 ms/round, round slower).
    if (lg_tail_next_ && !lg_capturing_ && verify_mode && dtf == nullptr && !join_prof && defer_bookkeeping &&
        tl_pending_moe_combine.owner == this && tl_pending_moe_combine.defer_combine &&
        layer_idx + 1u < S::kNumLayers && layer_idx + 1u >= lg_from_ && promo_deferred_pos_ >= promo_deferred_.size()) {
        (void) cuda_stream_query_ready(stream_);  // submit the CPU-result copy now
        if (!layer_graph_begin(layer_idx + 1u, err)) return false;
    }
    if (!tail_graph_begin()) return false;
    if (!det_flush()) return false;
    if (dtf) {
        uint64_t hg = 0, hc = 0;
        if (!det_hash_dev(d_b_block_out_, static_cast<size_t>(batch) * S::kHiddenSize * sizeof(float), hg, err)) return false;
        if (has_cpu_mask != 0u &&
            !det_hash_dev(d_b_tmp8192_, static_cast<size_t>(batch) * S::kHiddenSize * (cpu_ret_f16 ? 2u : 4u), hc, err))
            return false;
        std::fprintf(dtf, "M %llu %u gpu %016llx cpu %016llx uh %u um %u up %u gm %x cm %x\n",
                     static_cast<unsigned long long>(g_det_trace.call), layer_idx, static_cast<unsigned long long>(hg),
                     static_cast<unsigned long long>(hc), num_unique_hits, num_unique_misses, tr_u_pcie, has_gpu_mask,
                     has_cpu_mask);
    }
    if (tl_pending_moe_combine.owner == this && tl_pending_moe_combine.defer_combine) {
        tl_pending_moe_combine.has_gpu_mask = has_gpu_mask;
        tl_pending_moe_combine.has_cpu_mask = has_cpu_mask;
        tl_pending_moe_combine.cpu_out_f16 = cpu_ret_f16;
        tl_pending_moe_combine.valid = true;
    } else if (cpu_ret_f16) {
        if (!kernels::add_gated_shared_batch_f16_cpu(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                                     reinterpret_cast<const uint16_t*>(d_b_tmp8192_),
                                                     has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
            return false;
        }
    } else {
        if (!kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                             has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                             has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
            return false;
        }
    }
    if (join_prof) {
        if (!cuda_event_record(ev_combine_done_, stream_, err)) return false;
        if (!cuda_event_sync(ev_combine_done_, err)) return false;
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_gpu_done_));
        if (cache_policy_v2_) {
            update_gpu_arm_ema(gpu_base_ms_, gpu_per_hit_ms_, num_unique_hits, g_ms);
        }
        const double join_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_pre_h2d_));
        const double cpu_bubble_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_gpu_done_, ev_pre_h2d_)));
        const double ret_comb_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_pre_h2d_, ev_combine_done_)));
        const double c_ms = std::chrono::duration<double, std::milli>(t_cpu_ready - t_rtr_ready).count();
        auto& lj = stats_.layer_join[layer_idx];
        lj.calls += 1;
        lj.hit_pairs += total_hit_pairs;
        lj.miss_pairs += total_miss_pairs_prof;
        lj.unique_hits += num_unique_hits;
        lj.unique_misses += num_unique_misses;
        lj.gpu_arm_ms += g_ms;
        lj.cpu_arm_ms += c_ms;
        lj.cpu_compute_ms += layer_cpu_compute_ms;
        lj.join_max_ms += std::max(g_ms, c_ms);
        lj.join_gpu_ms += join_gpu_ms;
        lj.cpu_bubble_ms += cpu_bubble_ms;
        lj.gpu_excess_ms += std::max(0.0, g_ms - c_ms);
        lj.return_combine_ms += ret_comb_ms;
        if (c_ms > g_ms) lj.cpu_bound_calls += 1;
    }

    // 6. Phase 3 + Phase 9C Reuse-Gated Round-Boundary Expert Promotion (planned off-path after lm_head!):
    //    Under EXTENSA_CACHE_POLICY_V2=1, deferred to apply_deferred_round_bookkeeping() in idle-DDR5 window.
    if (!defer_bookkeeping && num_unique_misses > 0 && n_slots >= S::kTopK) {
        if (expert_last_miss_step_.size() != S::kTotalExperts) {
            expert_last_miss_step_.assign(S::kTotalExperts, 0u);
        }
        static const bool reuse_gate_enabled = []() {
            const char* env = std::getenv("EXTENSA_CACHE_REUSE_GATE");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const uint32_t cur_step = static_cast<uint32_t>(lrfu_step_counter_);
        const bool cache_full = (free_slot_cursor_ >= n_slots);
        if (cache_full && verify_mode && !force_midround) {
            const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                                       (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
            const float min_victim_sc = heap_min_score();
            const float legacy_thresh = min_victim_sc * (severe_spike ? 1.02f : 1.05f);
            constexpr uint32_t kMaxLayerPromoCand = 2u;
            uint32_t cand_gids[kMaxLayerPromoCand]{};
            float cand_scores[kMaxLayerPromoCand]{};
            uint32_t n_cand = 0u;

            for (uint32_t mi = 0; mi < num_unique_misses; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (w_->is_expert_cpu_only(gid)) continue;
                const uint32_t prev_step = expert_last_miss_step_[gid];
                expert_last_miss_step_[gid] = cur_step;
                const uint32_t steps_since =
                    (prev_step > 0u && cur_step >= prev_step) ? (cur_step - prev_step) : 0xFFFFFFFFu;
                const float sc = expert_lrfu_[gid];
                if (promo_queued_bit_[gid] != 0) continue;
                if (reuse_gate_enabled) {
                    if (!should_admit_expert_swap(sc, min_victim_sc, miss_cnt[e], steps_since, severe_spike)) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                } else {
                    if (miss_cnt[e] < 2u && miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    if (sc < legacy_thresh) continue;
                }

                // Keep top kMaxLayerPromoCand candidates in this layer by LRFU score.
                if (n_cand < kMaxLayerPromoCand) {
                    uint32_t pos = n_cand++;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                } else if (sc > cand_scores[kMaxLayerPromoCand - 1u]) {
                    uint32_t pos = kMaxLayerPromoCand - 1u;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                }
            }
            for (uint32_t ci = 0u; ci < n_cand; ++ci) {
                const uint32_t gid = cand_gids[ci];
                promo_queued_bit_[gid] = 1;
                promo_queue_.push_back(gid);
            }
        } else {
            auto is_used = [&](int32_t s) {
                for (uint32_t i = 0; i < n_used_slots; ++i) if (layer_used_slots[i] == s) return true;
                for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
                return false;
            };
            uint32_t promoted_this_layer = 0;
            const uint32_t max_promo = cache_full ? 1u : 8u;
            for (uint32_t mi = 0; mi < num_unique_misses && promoted_this_layer < max_promo; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (w_->is_expert_cpu_only(gid)) continue;
                if (promo_queued_bit_[gid] != 0) continue;
                if (cache_full && miss_cnt[e] < 2u) {
                    if (miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    miss_seen_bit_[gid] = 0;
                }
                bool in_flight = false;
                PromoSlot* free_ps = nullptr;
                for (auto& ps : promo_ring_) {
                    if (ps.active && ps.expert_gid == gid) in_flight = true;
                    if (!ps.active && !free_ps) free_ps = &ps;
                }
                if (in_flight) continue;
                if (!free_ps) break;

                int32_t victim = -1;
                if (free_slot_cursor_ < n_slots) {
                    victim = static_cast<int32_t>(free_slot_cursor_++);
                } else if (!heap_slot_.empty()) {
                    const float min_sc = heap_min_score();
                    if (expert_lrfu_[gid] >= min_sc * 1.05f) {
                        std::vector<uint32_t> skipped;
                        while (!heap_slot_.empty()) {
                            const int32_t cand = heap_pop_min();
                            if (cand < 0) break;
                            if (!is_used(cand)) {
                                const int32_t eg = slot_to_expert_[cand];
                                const float sc = (eg >= 0) ? expert_lrfu_[eg] : -1.0f;
                                if (expert_lrfu_[gid] >= sc * 1.05f) {
                                    victim = cand;
                                } else {
                                    skipped.push_back(static_cast<uint32_t>(cand));
                                }
                                break;
                            }
                            skipped.push_back(static_cast<uint32_t>(cand));
                            if (skipped.size() >= 16u) break;
                        }
                        for (uint32_t s : skipped) heap_push(s);
                    }
                }
                if (victim < 0) continue;

                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
                if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
                if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                if (w_->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                    if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, copy_stream_, err)) return false;
                } else {
                    std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                    if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, copy_stream_, err)) return false;
                }
                if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
                free_ps->vram_slot = static_cast<uint32_t>(victim);
                free_ps->expert_gid = gid;
                free_ps->active = true;
                ++promoted_this_layer;
            }
        }
    }
    return true;
}

// Stage 5B + B3: Sync 40 KB expert_to_slot_ mirror to GPU ONCE per round when frozen mid-round (or all_vram)!
// allow_block=false (pre_verify_during_draft): leave a pending promo ring for forward_chunk() instead of waiting.
bool Qwen4Engine::sync_expert_map_for_verify(bool verify_mode, std::string& err, bool allow_block) {
    using S = Qwen4A3BShape;
    if ((verify_mode || free_slot_cursor_ >= S::kTotalExperts) &&
        (free_slot_cursor_ >= active_expert_slots_ || free_slot_cursor_ >= S::kTotalExperts) &&
        d_expert_to_slot_ != nullptr) {
        bool any_ring = false;
        for (const auto& ps : promo_ring_) {
            if (ps.active) { any_ring = true; break; }
        }
        if (any_ring && !allow_block) return true;
        if (any_ring) {
            if (!sync_copy_streams(err)) return false;
            for (auto& ps : promo_ring_) {
                if (ps.active) {
                    if (ps.vram_slot < active_expert_slots_) {
                        slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                        expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                        heap_push(ps.vram_slot);
                        device_expert_map_dirty_ = true;
                    }
                    ps.active = false;
                }
            }
        }
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
    }
    return true;
}

// Verify-prologue steps that do not need the drafted tokens, run by draft() between the graph launch and its wait
// (EXTENSA_PRE_VERIFY_HOOK=0 disables). Same steps and order as forward_chunk(), which repeats them as no-ops.
// The draft graph runs on stream_, so the expert-map upload lands after it and before the verify, as before.
void Qwen4Engine::pre_verify_during_draft() {
    if (!pre_verify_err_.empty()) return;
    std::string e;
    // The anchor PLE fetch is reaped here only if it already finished: blocking on a slow read here would also
    // hold back the host work after the draft that used to overlap it.
    const bool ple_ready = !ple_anchor_pf_pending_ || ple_worker_.done();
    bool ok = !ple_ready || ple_anchor_prefetch_wait(e);
    g_round_trace.xm(26);
    ok = ok && drain_round_promotions(/*blocking=*/false, e);
    g_round_trace.xm(27);
    ok = ok && sync_expert_map_for_verify(/*verify_mode=*/true, e, /*allow_block=*/false);
    if (!ok) pre_verify_err_ = e.empty() ? std::string("pre_verify_during_draft failed") : e;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids,
                                uint32_t batch,
                                bool compute_last_logits,
                                std::string& err,
                                bool verify_mode,
                                bool greedy_verify,
                                int32_t* verify_argmax_out_dev,
                                int32_t* verify_topk_ids_dev,
                                float* verify_topk_vals_dev,
                                uint32_t verify_topk_k,
                                uint32_t branch_split,
                                const uint16_t* vision_embs_bf16,
                                uint32_t* vision_cursor,
                                uint32_t vision_emb_count,
                                const int32_t* d_mrope_pos3d_all,
                                TreeSpecDesc tree) {
    using S = Qwen4A3BShape;
    if (batch == 0) return true;
    // Layer-gated promotion copies are issued by verify layers only; any other forward issues the rest first.
    if (!verify_mode && promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) {
        return false;
    }
    if (batch == 1 && !verify_mode && vision_embs_bf16 == nullptr && d_mrope_pos3d_all == nullptr) {
        return forward_token(token_ids[0], compute_last_logits, err);
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_chunk";
        return false;
    }
    if (verify_mode && (!drafter_ || batch > kMaxVerifyWindow)) {
        err = "invalid verify_mode batch size";
        return false;
    }
    if (verify_mode) {
        g_round_trace.mark(RoundTrace::hFc0);
        g_round_trace.gpu(RoundTrace::kV0, stream_);
    }
    if (!pre_verify_err_.empty()) {
        err = pre_verify_err_;
        pre_verify_err_.clear();
        return false;
    }
    if (!ple_anchor_prefetch_wait(err)) return false;
    if (verify_mode) g_round_trace.xm(11);

    // 0. Validate token IDs & compute PLE row IDs upfront at round entry so NVMe io_uring PLE reads
    //    can launch asynchronously BEFORE round housekeeping + Layer 0 (hiding ~0.6-0.7 ms/round!).
    uint64_t ple_rows_stack[kMaxPrefillBatch * S::kPleNumHeads];
    std::vector<uint64_t> ple_rows_vec;
    uint64_t* ple_rows_ptr = ple_rows_stack;
    if (batch > kMaxPrefillBatch) {
        ple_rows_vec.resize(static_cast<size_t>(batch) * S::kPleNumHeads);
        ple_rows_ptr = ple_rows_vec.data();
    }
    const int32_t init_prev1 = prev_tok1_;
    const int32_t init_prev2 = prev_tok2_;
    int32_t cur_p1 = init_prev1;
    int32_t cur_p2 = init_prev2;
    int32_t next_prev1 = init_prev1;
    int32_t next_prev2 = init_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        if (tree.has_branch() && t < tree.n_nodes) {
            int32_t tp1 = init_prev1;
            int32_t tp2 = init_prev2;
            if (t > 0u) {
                const uint32_t p = tree.parent[t];
                tp1 = token_ids[p];
                tp2 = (p == 0u) ? init_prev1 : token_ids[tree.parent[p]];
            }
            compute_ple_row_ids(tok, tp1, tp2, w_->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
        } else {
            if (branch_split > 0u && t == branch_split) {
                cur_p2 = init_prev1;
                cur_p1 = token_ids[0];
            }
            compute_ple_row_ids(tok, cur_p1, cur_p2, w_->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
            cur_p2 = cur_p1;
            cur_p1 = tok;
            if (branch_split == 0u || t < branch_split) {
                next_prev2 = next_prev1;
                next_prev1 = tok;
            }
        }
    }

    struct AsyncPleJobCtx {
        Qwen4Engine* engine;
        const uint64_t* rows;
        uint32_t n_tok;
        uint8_t* dst;
    };
    AsyncPleJobCtx ple_job_ctx{this, ple_rows_ptr, batch, h_b_ple_fp8_};
    bool ple_host_ready = false;
    bool ple_async_submitted = false;
    struct ScopedPleWorkerWait {
        AsyncPleWorker* worker;
        bool* active;
        ~ScopedPleWorkerWait() {
            if (worker && active && *active) {
                worker->wait_ignore();
                *active = false;
            }
        }
    } ple_wait_guard{&ple_worker_, &ple_async_submitted};

    if (verify_mode && ple_early_submit_enabled() && h_b_ple_fp8_ != nullptr && !ple_cache_tags_.empty()) {
        const uint32_t total_ple = batch * S::kPleNumHeads;
        bool any_ple_miss = false;
        for (uint32_t i = 0u; i < total_ple; ++i) {
            const uint64_t gid = ple_rows_ptr[i];
            if (ple_cache_tags_[ple_cache_layout_.index(gid)] != gid) {
                any_ple_miss = true;
                break;
            }
        }
        if (!any_ple_miss) {
            for (uint32_t i = 0u; i < total_ple; ++i) {
                const uint32_t idx = ple_cache_layout_.index(ple_rows_ptr[i]);
                std::memcpy(h_b_ple_fp8_ + static_cast<size_t>(i) * S::kPleRowDim,
                            ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                            S::kPleRowDim);
            }
            stats_.ple_ram_hits += total_ple;
            ple_host_ready = true;
        } else {
            ple_async_submitted = true;
            ple_worker_.submit(
                [](void* raw, std::string& jerr) -> bool {
                    auto* c = static_cast<AsyncPleJobCtx*>(raw);
                    return c->engine->fetch_ple_batch_with_cache(c->rows, c->n_tok, c->dst, jerr);
                },
                &ple_job_ctx);
        }
    }

    if (verify_mode) g_round_trace.xm(12);
    static const bool promo_nowait = []() {
        const char* env = std::getenv("EXTENSA_PROMO_NOWAIT");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    if (!wait_commit_on_stream(err)) return false;
    if (drafter_ && drafter_->has_pending_commit()) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
    }
    if (verify_mode) g_round_trace.xm(13);
    // Phase 9C NOWAIT drain: victims are already detached from expert_to_slot_ when DMA launches, so if a burst
    // promo batch is still in flight on copy_stream_, never stall the next verify round waiting on it!
    if (!drain_round_promotions(/*blocking=*/verify_mode && !promo_nowait, err)) return false;
    if (verify_mode) g_round_trace.xm(14);
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) return false;
    if (verify_mode) g_round_trace.xm(15);
    if (!sync_expert_map_for_verify(verify_mode, err, /*allow_block=*/true)) return false;
    if (verify_mode) g_round_trace.xm(16);
    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;

    // Zero-copy immutable ReplaySSM + Stage 4 R4 immutable conv/PLE verify:
    // During verify_mode, d_gdn_state_, d_gdn_conv_hist_, and d_ple_hist_ are read-only;
    // exact commit runs once after accept for all 30 GDN layers + PLE!
    auto q6_proj = [&](const ops::Q6Matrix& m, const float* x, float* y) -> bool {
        if (batch <= 8u) {
            return ops::gemv_q6_batch(m, x, y, batch, stream_, err);
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = std::min<uint32_t>(8u, batch - off);
            if (!ops::gemv_q6_batch(m, x + static_cast<size_t>(off) * m.cols,
                                    y + static_cast<size_t>(off) * m.rows, b, stream_, err)) {
                return false;
            }
        }
        return true;
    };

    // 1. Advance n-gram predecessors & gather embeddings into persistent pinned host buffers
    prev_tok1_ = next_prev1;
    prev_tok2_ = next_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
            tok == vision_.config().image_token_id) {
            if (*vision_cursor >= vision_emb_count) {
                err = "vision embedding cursor overflow in forward_chunk";
                return false;
            }
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        } else {
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        }
    }

    if (verify_mode) g_round_trace.xm(22);
    // Verify rounds: small pinned->device copies go through a kernel (EXTENSA_ZC_SMALL=0 disables), not the copy engine.
    const bool zc_small = verify_mode && d_pinned_map_ != nullptr;
    // EXTENSA_EMB_DIRECT (default on): in verify rounds the replicate kernel reads the bf16 rows straight from the
    // mapped pinned block (same bytes) instead of a copy kernel into d_b_emb_bf16_ first: one launch less while the
    // GPU waits for the round to start. 0 restores the copy kernel.
    static ::extensa::EnvOnce kEnv_emb_direct{"EXTENSA_EMB_DIRECT"};
    const char* emb_direct_env = kEnv_emb_direct.get();
    const bool emb_direct = zc_small && !(emb_direct_env != nullptr && emb_direct_env[0] != '\0' && std::atoi(emb_direct_env) == 0);
    if (emb_direct) {
        // nothing to copy: replicate below reads pinned_dev(h_b_emb_)
    } else if (zc_small) {
        if (!dflash2_kernels::copy_bytes_kernel(d_b_emb_bf16_, pinned_dev(h_b_emb_), batch * S::kHiddenSize * sizeof(uint16_t),
                                                stream_, err)) {
            return false;
        }
    } else if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) {
        return false;
    }
    const uint16_t* emb_src = emb_direct ? static_cast<const uint16_t*>(pinned_dev(h_b_emb_)) : d_b_emb_bf16_;
    if (!kernels::replicate_embed_bf16_to_hc(emb_src, d_b_R_, S::kHiddenSize, S::kHcCount, stream_, err, batch)) {
        return false;
    }
    if (verify_mode) g_round_trace.xm(17);

    // Reap early async PLE NVMe io_uring fetch right before Layer 1 PLE consumption (or fetch synchronously
    // when EXTENSA_PLE_EARLY_SUBMIT=0 / non-verify chunk).
    bool ple_batch_fetched = false;
    auto ensure_ple_batch_ready = [&]() -> bool {
        if (ple_batch_fetched) return true;
        ple_batch_fetched = true;
        struct RtPle {
            bool on;
            std::chrono::steady_clock::time_point t;
            ~RtPle() { if (on) g_round_trace.ple_us += g_round_trace.since(t); }
        } rt_ple{verify_mode && g_round_trace.on(), std::chrono::steady_clock::now()};
        if (ple_async_submitted) {
            ple_async_submitted = false;
            if (!ple_worker_.wait(err)) return false;
        } else if (!ple_host_ready) {
            if (!fetch_ple_batch_with_cache(ple_rows_ptr, batch, h_b_ple_fp8_, err)) return false;
        }
        if (zc_small) {
            return dflash2_kernels::copy_bytes_kernel(d_b_ple_fp8_, pinned_dev(h_b_ple_fp8_), batch * S::kPleEmbedDim, stream_, err);
        }
        return cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, stream_, err);
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;
    const bool fuse_v2 = decode_fuse_v2_enabled();
    ScopedPendingMoeCombineClear clear_pending_combine;

    auto prof_start = [&]() {
        if (profile_ && verify_mode) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_ && verify_mode) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // Track D3: Per-layer pre-MoE CUDA Graphs (40 graphs + CUDA 12.8+ IF conditional nodes) +
    // full 40-layer verify graph hook for all_vram (24-96 GB cards).
    static const bool disable_dev_plan_g = (std::getenv("EXTENSA_DISABLE_DEV_PLAN") != nullptr &&
                                            std::atoi(std::getenv("EXTENSA_DISABLE_DEV_PLAN")) != 0);
    static const bool force_midround_g = (std::getenv("EXTENSA_MIDROUND_PROMO") != nullptr &&
                                          std::atoi(std::getenv("EXTENSA_MIDROUND_PROMO")) != 0);
    const bool all_vram_g = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts);
    const bool dev_plan_ready_g = (!disable_dev_plan_g && !force_midround_g && verify_mode &&
                                   d_expert_to_slot_ != nullptr && w_->expert_cache_vram.base() != nullptr &&
                                   free_slot_cursor_ >= active_expert_slots_ && !device_expert_map_dirty_);
    const bool use_decode_graph = (decode_graph_enabled() && decode_graphs_.is_initialized() &&
                                   dev_plan_ready_g && batch >= 1u && batch <= 8u && branch_split == 0u && !tree.has_branch() &&
                                   !profile_ && !has_nvme_spilled_kv() &&
                                   d_mrope_pos3d_all == nullptr && rope_delta_ == 0 &&
                                   d_idx_scores_ == d_idx_scores_static_ &&
                                   static_cast<uint64_t>(base_pos + static_cast<int32_t>(batch)) <= kStaticIdxScoresMaxCtx);

    // EXTENSA_LAYER_GRAPH: capture each layer's pre-router segment (see layer_graph_end_launch). Not with the
    // diagnostics that read GPU results inside the segment, and not on the first verify calls of the process
    // (their lazy allocations).
    const bool lg_on = (verify_mode && !use_decode_graph && blas_.is_sm61() && batch >= 1u && batch <= 8u &&
                        (lg_override_ >= 0 ? lg_override_ == 1 : layer_graph_enabled()) && !lg_failed_ && !profile_ && !g_la_trace.on() &&
                        !has_nvme_spilled_kv() && (lg_warm_calls_ >= 2u));
    if (verify_mode && lg_warm_calls_ < 2u) ++lg_warm_calls_;
    // First graphed layer (EXTENSA_LAYER_GRAPH_FROM, default 0). Layer 1's capture runs while the GPU works on layer
    // 0 (its PLE read is waited for before the capture); layer 0 starts on an idle GPU, so its head stays eager (see
    // lg_l0_split below). EXTENSA_LAYER_GRAPH_FROM=2 restores eager layers 0-1.
    static const uint32_t lg_from = []() {
        const char* e = std::getenv("EXTENSA_LAYER_GRAPH_FROM");
        return (e != nullptr && e[0] != '\0') ? static_cast<uint32_t>(std::atoi(e)) : 0u;
    }();
    static const bool lg_tail_on = []() {
        const char* e = std::getenv("EXTENSA_LAYER_GRAPH_TAIL");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;  // opt-in: slower in the 16K profile (see GRAPHS.md)
    }();
    lg_from_ = (lf_override_ >= 0) ? static_cast<uint32_t>(lf_override_) : lg_from;
    const uint32_t lg_from_eff = lg_from_;
    // Layer 0 graphed (EXTENSA_LAYER_GRAPH_FROM=0): the GPU is idle at its start, so its head (attention HC read and
    // the GDN input projection) runs eagerly and the rest is captured while the GPU works on the head
    // (EXTENSA_LAYER_GRAPH_L0_SPLIT=0 captures the whole layer).
    static const bool lg_l0_split = []() {
        const char* e = std::getenv("EXTENSA_LAYER_GRAPH_L0_SPLIT");
        return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
    }();
    const bool lg_l0_late = lg_on && lg_from_eff == 0u && lg_l0_split && !w_->layers[0].is_qsa;
    lg_tail_next_ = lg_on && lg_tail_on;
    // EXTENSA_TAIL_GRAPH / EXTENSA_LMHEAD_GRAPH (see tail_graph_enabled / lmhead_graph_enabled).
    tg_on_ = lg_on && !lg_tail_on && (tg_override_ >= 0 ? tg_override_ == 1 : tail_graph_enabled());
    const bool lm_g_on = lg_on && (lm_override_ >= 0 ? lm_override_ == 1 : lmhead_graph_enabled());
    struct LgGuard {
        Qwen4Engine* e;
        ~LgGuard() { e->layer_graph_abort(); e->lg_tail_next_ = false; e->tg_on_ = false; }
    } lg_guard{this};

    bool run_layers_loop = true;
    bool is_sparse_now_g = false;
    DecodeGraphKey gkey{};
    std::array<uint32_t, S::kNumLayers> layer_gdn_idx{};
    std::array<uint32_t, S::kNumLayers> layer_qsa_idx{};
    const int32_t budget_g = static_cast<int32_t>(w_->config.indexer_budget);
    const int32_t* d_base_pos_g = decode_graphs_.device_base_pos_ptr();
    const uint32_t static_scores_stride_g = static_cast<uint32_t>(d_idx_scores_cap_blocks_);
    float* qsa_split_buf_g = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
    const uint32_t chunk_split_floats_g = (d_logits_ != nullptr)
        ? (static_cast<uint32_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize)
        : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    const bool use_sm61_q8_g = blas_.is_sm61();
    auto* d_x_q8_g = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes_g = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes_g);
    auto* d_inter_q8_g = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes_g = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes_g);
    uint8_t* cache_base_g = w_->expert_cache_vram.base();

    auto record_ple_and_pre_branch = [&](uint32_t l, std::string& rerr) -> bool {
        const auto& lw = w_->layers[l];
        const bool layer_attn_xn_ready = (l >= 2u);
        if (l == S::kPleLayerIndex) {
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, rerr))
                return false;
            if (!ops::gemv_q6_batch(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_, batch, stream_, rerr)) return false;
            if (!ops::gemv_q6_batch(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_, batch, stream_, rerr)) return false;
            float* ple_norm_buf = d_verify_ple_norm_;
            if (fuse_v2) {
                if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                                      w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                                                      ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                                      stream_, rerr, batch)) {
                    return false;
                }
                if (!kernels::ple_dilated_conv_residual_gated_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d,
                                                                     d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                                     S::kHiddenSize, S::kHcCount, batch, stream_, rerr,
                                                                     /*write_hist=*/false)) {
                    return false;
                }
            } else {
                if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_key, d_b_xn_, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, rerr, batch))
                    return false;
                if (!kernels::rmsnorm_per_stream(d_b_R_, w_->ple_norm_query, d_b_hc_gate_, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, rerr, batch))
                    return false;
                if (!kernels::ple_gate_broadcast(d_b_xn_, d_b_hc_gate_, d_b_block_out_, d_b_tmp8192_, S::kHiddenSize,
                                                 S::kHcCount, stream_, rerr, batch))
                    return false;
                if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_conv, ple_norm_buf, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, rerr, batch))
                    return false;
                if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d, d_b_tmp8192_, d_b_R_,
                                                               S::kHcStreamDim, batch, stream_, rerr,
                                                               nullptr, 0, 0, /*write_hist=*/false, 0u))
                    return false;
            }
        }
        uint16_t* attn_mixed_f16 = (!use_sm61_q8_g && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, rerr, layer_attn_xn_ready, attn_mixed_f16)) return false;
        if (drafter_ && l > 0u) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, rerr)) return false;
            }
        }
        if (!lw.is_qsa) {
            const uint32_t gi = layer_gdn_idx[l];
            float* gdn_conv_in = d_verify_gdn_conv_in_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnQkvDim;
            if (batch <= 8u) {
                if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                                   d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                                   batch, stream_, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_batch(lw.gdn_qkv, d_b_mixed_, gdn_conv_in, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.gdn_z, d_b_mixed_, d_b_tmp4096_, batch, stream_, rerr)) return false;
                if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_b_mixed_,
                                               d_b_small_a_, d_b_small_b_,
                                               batch, S::kGdnValHeads, S::kHiddenSize, stream_, rerr)) {
                    return false;
                }
            }
            float* qkv_base = (d_verify_gdn_qkv_ != nullptr)
                                  ? (d_verify_gdn_qkv_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnQkvDim)
                                  : d_b_xn_;
            float* gate_base = d_verify_gdn_gate_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnValHeads;
            float* beta_base = d_verify_gdn_beta_ + static_cast<size_t>(gi) * kMaxVerifyWindow * S::kGdnValHeads;
            if (fuse_v2) {
                if (!dflash2_kernels::gdn_conv_silu_preprocess_window(
                        d_gdn_conv_hist_[gi], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                        d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                        batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                        eps, stream_, rerr, /*write_hist=*/false, 0u)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_conv_silu_window(d_gdn_conv_hist_[gi], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                                                   batch, S::kGdnQkvDim, nullptr, 0, 0,
                                                   stream_, rerr, /*write_hist=*/false, 0u)) {
                    return false;
                }
                if (!kernels::gdn_preprocess_window(qkv_base, d_b_small_a_, d_b_small_b_,
                                                    lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                                                    batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                                    eps, stream_, rerr)) {
                    return false;
                }
            }
            if (gdn_state_fp16_) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gi]),
                                                       qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                       batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, rerr,
                                                       d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/false,
                                                       d_b_hc_gate_, 0u)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gi]),
                                                   qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                   batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, stream_, rerr,
                                                   d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/false,
                                                   d_b_hc_gate_, 0u)) {
                    return false;
                }
            }
            if (!ops::gemv_q6_batch(lw.gdn_out, d_b_tmp4096_, d_b_block_out_, batch, stream_, rerr)) return false;
        } else {
            const uint32_t qi = layer_qsa_idx[l];
            if (batch <= 8u) {
                if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                   d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                                   batch, stream_, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_batch(lw.qsa_q, d_b_mixed_, d_b_tmp8192_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_, batch, stream_, rerr)) return false;
                if (!ops::gemv_q6_batch(lw.idx_qk, d_b_mixed_, d_b_tmp512_, batch, stream_, rerr)) return false;
            }
            const auto kv = kv_view(qi);
            if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                      stream_, rerr, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_pos_g)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, d_idx_tail_[qi], nullptr,
                                                      base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, w_->config.rope_theta,
                                                      d_verify_idx_tail_snaps_[0],
                                                      idx_tail_snap_stride_bytes_, idx_tail_off_[qi],
                                                      stream_, rerr, kv, 0u, nullptr, 0, nullptr, TreeSpecDesc{}, 0ull, d_base_pos_g)) {
                return false;
            }
        }
        return true;
    };

    auto record_qsa_branch = [&](uint32_t l, bool sparse, std::string& rerr) -> bool {
        const auto& lw = w_->layers[l];
        const uint32_t qi = layer_qsa_idx[l];
        const auto kv = kv_view(qi);
        if (!sparse) {
            return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                           d_b_tmp8192_, d_b_tmp4096_,
                                                           base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                           S::kQsaHeadDim, stream_, rerr, nullptr, 0, kv,
                                                           qsa_split_buf_g, 0u, chunk_split_floats_g, TreeSpecDesc{}, d_base_pos_g);
        }
        if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                d_idx_scores_, static_scores_stride_g, d_idx_cells_,
                                                base_pos, batch, budget_g,
                                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                eps, w_->config.rope_theta, stream_, rerr, kv, 0u,
                                                0, nullptr, false, false, nullptr, TreeSpecDesc{}, d_base_pos_g)) {
            return false;
        }
        return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                       d_b_tmp8192_, d_b_tmp4096_,
                                                       base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                       S::kQsaHeadDim, stream_, rerr,
                                                       d_idx_cells_, budget_g, kv,
                                                       qsa_split_buf_g, 0u, chunk_split_floats_g, TreeSpecDesc{}, d_base_pos_g);
    };

    auto record_post_attn_to_shared = [&](uint32_t l, bool emit_d2h_and_event, std::string& rerr) -> bool {
        const auto& lw = w_->layers[l];
        if (lw.is_qsa) {
            if (!ops::gemv_q6_batch(lw.qsa_o, d_b_tmp4096_, d_b_block_out_, batch, stream_, rerr)) return false;
        }
        if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, rerr, batch))
            return false;
        uint16_t* mlp_mixed_f16 = (!use_sm61_q8_g && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, rerr, /*xn_ready=*/true, mlp_mixed_f16)) return false;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, stream_, rerr, mlp_mixed_f16)) return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, rerr))
                return false;
        }
        if (fuse_v2) {
            if (!dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                    cache_base_g, w_->expert_layout.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, rerr)) {
                return false;
            }
        } else {
            if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, rerr, batch)) {
                return false;
            }
            if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                               d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                                               cache_base_g, w_->expert_layout.slot_bytes, batch,
                                               d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                               d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, rerr)) {
                return false;
            }
        }
        if (emit_d2h_and_event) {
            if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, rerr)) return false;
            if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, rerr)) return false;
            if (!all_vram_g) {
                const bool use_gpu_q8_f16_g = (cache_policy_v2_ && verify_mode &&
                                               d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                               cpu_pool_.moe_v2_enabled() && !(igpu_enabled_ && vk_igpu_.is_ready()));
                if (use_gpu_q8_f16_g) {
                    const uint32_t q8_ng_g = S::kHiddenSize >> 4;
                    const size_t q8_even_g = static_cast<size_t>(batch) * q8_ng_g * 8u;
                    const size_t q8_odd_g = q8_even_g;
                    const size_t q8_bias_g = q8_even_g * 2u;
                    const size_t q8_scale_g = q8_bias_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(int32_t);
                    const size_t q8_total_g = q8_scale_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(float);
                    if (!kernels::quantize_f32_to_q8_16_interleaved(
                            d_b_mixed_,
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_g),
                            reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_g),
                            reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_g),
                            S::kHiddenSize, batch, stream_, rerr)) {
                        return false;
                    }
                    if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_g, stream_, rerr)) return false;
                } else {
                    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, rerr)) return false;
                }
            }
            if (!cuda_event_record_external(ev_router_, stream_, rerr)) return false;
        }
        return ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                    lw.shared_expert_gate,
                                                    d_b_mixed_, d_x_bf16_scratch_,
                                                    reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                    d_b_tmp2048_, d_b_small_b_, batch, stream_, rerr,
                                                    /*x_f16_ready=*/(mlp_mixed_f16 != nullptr));
    };

    auto record_moe_hits = [&](std::string& rerr) -> bool {
        const auto& el = w_->expert_layout;
        if (use_sm61_q8_g) {
            return ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8_g, d_x_sc_g, d_inter_q8_g, d_inter_sc_g, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, stream_, rerr, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_, 0.0f, 0.0f,
                (all_vram_g && fuse_v2) ? nullptr : (moe_det_ ? d_moe_det_acc_ : nullptr));
        }
        return ops::nvfp4_experts_batch_grouped(
            d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
            batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
            d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
            batch, S::kHiddenSize, S::kMoeInter,
            el.gate_data_off, el.gate_scale_off,
            el.up_data_off, el.up_scale_off,
            el.down_data_off, el.down_scale_off,
            el.meta_off, stream_, rerr, /*zero_out=*/true,
            /*x_f16_dev=*/d_x_bf16_scratch_,
            /*x_f16_ready=*/true,
            /*num_unique_dev=*/d_num_unique_hits_);
    };

    if (use_decode_graph) {
        uint32_t gi = 0u, qi = 0u;
        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            layer_gdn_idx[l] = gi;
            layer_qsa_idx[l] = qi;
            if (w_->layers[l].is_qsa) {
                ++qi;
            } else {
                ++gi;
            }
        }
        is_sparse_now_g = (base_pos + static_cast<int32_t>(batch) > budget_g);
        DecodeGraphParams gparams{};
        gparams.base_pos = base_pos;
        gparams.n_tok = batch;
        gparams.is_sparse = is_sparse_now_g ? 1u : 0u;
        gparams.has_hits = 1u;
        gparams.rope_delta = rope_delta_;
        if (!decode_graphs_.update_round_params(gparams, stream_, err)) return false;

        const bool use_gpu_q8_f16_key = (!all_vram_g && cache_policy_v2_ && verify_mode &&
                                         d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr &&
                                         h_b_cpu_out_f16_ != nullptr && cpu_pool_.moe_v2_enabled() &&
                                         !(igpu_enabled_ && vk_igpu_.is_ready()));
        gkey = DecodeGraphKey{batch,
                              q4_kv_,
                              gdn_state_fp16_,
                              fuse_v2,
                              drafter_ != nullptr,
                              all_vram_g,
                              pdl_enabled(),
                              ops::hc_1launch_enabled(),
                              blas_.is_sm61(),
                              d_idx_scores_,
                              stream_,
                              d_kv_page_ptrs_,
                              d_idx_page_ptrs_,
                              d_verify_gdn_qkv_,
                              use_gpu_q8_f16_key,
                              /*gdn_deferred_fold=*/false};

        if (all_vram_g && fuse_v2) {
            if (!ensure_ple_batch_ready()) return false;
            DecodeGraphManager::AllVramLayerCallbacks av_cbs{};
            av_cbs.is_qsa_layer = [&](uint32_t l) { return w_->layers[l].is_qsa; };
            av_cbs.record_pre_qsa = [&](uint32_t l, std::string& rerr) {
                return record_ple_and_pre_branch(l, rerr);
            };
            av_cbs.record_qsa_body = [&](uint32_t l, bool sparse, std::string& rerr) {
                return record_qsa_branch(l, sparse, rerr);
            };
            av_cbs.record_post_qsa = [&](uint32_t l, std::string& rerr) -> bool {
                if (!record_post_attn_to_shared(l, /*emit_d2h_and_event=*/false, rerr)) return false;
                if (!record_moe_hits(rerr)) return false;
                const uint32_t full_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
                const float* next_gamma = nullptr;
                if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                    next_gamma = w_->layers[l + 1u].attn_hc.hc_norm;
                } else if (l + 1u == S::kNumLayers) {
                    next_gamma = w_->final_hc_mixer.hc_norm;
                }
                if (!dflash2_kernels::moe_combine_post_residual_rmsnorm(
                        d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                        nullptr, full_mask, 0u, d_b_hc_inject_,
                        next_gamma, next_gamma ? d_b_xn_ : nullptr,
                        S::kHiddenSize, S::kHcCount, eps, batch, stream_, rerr)) {
                    return false;
                }
                if (drafter_ && l + 1u == S::kNumLayers) {
                    const int slot = drafter_->tap_slot(l);
                    if (slot >= 0) {
                        if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, rerr)) return false;
                    }
                }
                return true;
            };
            if (!decode_graphs_.run_or_capture_all_vram_verify(gkey, is_sparse_now_g, av_cbs, stream_, err)) {
                return false;
            }
            if (!cuda_event_record(ev_promo_wait_, stream_, err)) return false;
            promo_wait_recorded_ = true;
            stats_.expert_cache_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            stats_.decode_expert_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            attn_xn_ready = true;
            run_layers_loop = false;
        }
    }

    if (verify_mode) {
        g_round_trace.mark(RoundTrace::hL0);
        g_round_trace.gpu(RoundTrace::kL0, stream_);
    }
    for (uint32_t l = 0; run_layers_loop && l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];
        if (verify_mode) g_round_trace.lm(l, 0);
        if (lg_on && l >= lg_from_eff && !lg_capturing_ && !(l == 0u && lg_l0_late)) {
            // Submit the previous layer's eager tail (CPU-result copy, combine) before capturing: WDDM starts eager
            // launches at once only while the GPU is idle, and the graph launch comes ~0.1 ms later.
            (void) cuda_stream_query_ready(stream_);
            if (l == S::kPleLayerIndex && !ensure_ple_batch_ready()) return false;  // host I/O wait outside the capture
            if (!layer_graph_begin(l, err)) return false;
        }
        if (verify_mode) g_round_trace.gpu_layer(g_round_trace.evS, l, 1u, stream_);

        if (use_decode_graph) {
            if (l == S::kPleLayerIndex) {
                if (!ensure_ple_batch_ready()) return false;
            }
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = lw.is_qsa;
            cbs.has_conditional_hits = !use_sm61_q8_g;
            cbs.d_num_unique_hits = d_num_unique_hits_;
            if (!lw.is_qsa) {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    if (!record_ple_and_pre_branch(l, rerr)) return false;
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, rerr);
                };
            } else {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    return record_ple_and_pre_branch(l, rerr);
                };
                cbs.record_qsa_dense = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/false, rerr);
                };
                cbs.record_qsa_sparse = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/true, rerr);
                };
                cbs.record_post_qsa_to_shared = [&](std::string& rerr) -> bool {
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, rerr);
                };
            }
            cbs.record_moe_hits = record_moe_hits;
            cbs.record_moe_zero = [&](std::string& rerr) -> bool {
                return cuda_memset_zero_async(d_b_block_out_, batch * S::kHiddenSize * sizeof(float), stream_, rerr);
            };
            if (!decode_graphs_.run_or_capture_layer_pre_moe(gkey, l, is_sparse_now_g, cbs, stream_, err)) {
                return false;
            }
            if (l == 0u && !ple_async_submitted) {
                if (!ensure_ple_batch_ready()) return false;
            }
        } else {

        // Layer 1 PLE block (fully batched; fuses 4 norm/gate launches into 1 under EXTENSA_DECODE_FUSE_V2=1!)
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_batch_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, err))
                return false;
            if (!q6_proj(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_)) return false;
            if (!q6_proj(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_)) return false;
            float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
            if (fuse_v2) {
                if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                                      w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                                                      ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                                      stream_, err, batch)) {
                    return false;
                }
                if (!kernels::ple_dilated_conv_residual_gated_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d,
                                                                     d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                                     S::kHiddenSize, S::kHcCount, batch, stream_, err,
                                                                     /*write_hist=*/!verify_mode, branch_split, tree)) {
                    return false;
                }
            } else {
                if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_key, d_b_xn_, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, err, batch))
                    return false;
                if (!kernels::rmsnorm_per_stream(d_b_R_, w_->ple_norm_query, d_b_hc_gate_, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, err, batch))
                    return false;
                if (!kernels::ple_gate_broadcast(d_b_xn_, d_b_hc_gate_, d_b_block_out_, d_b_tmp8192_, S::kHiddenSize,
                                                 S::kHcCount, stream_, err, batch))
                    return false;
                if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_conv, ple_norm_buf, S::kHiddenSize, S::kHcCount, eps,
                                                 stream_, err, batch))
                    return false;
                if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d, d_b_tmp8192_, d_b_R_,
                                                               S::kHcStreamDim, batch, stream_, err,
                                                               nullptr, 0, 0, /*write_hist=*/!verify_mode, branch_split, tree))
                    return false;
            }
            prof_end(stats_.prof_ple_gpu_ms);
            if (verify_mode) g_round_trace.kmark(l, 0, stream_);
        }

        // Attention Hyper-Connection Read
        uint16_t* attn_mixed_f16 = (!blas_.is_sm61() && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err, attn_xn_ready, attn_mixed_f16)) return false;
        if (verify_mode && batch <= LookaheadTrace::kMaxB && g_la_trace.on()) {
            if (!g_la_trace.alloc(err)) return false;
            if (!cuda_copy_d2d_async(g_la_trace.d_attn + static_cast<size_t>(l) * LookaheadTrace::kMaxB * S::kHiddenSize,
                                     d_b_mixed_, static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float), stream_, err))
                return false;
        }
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        if (verify_mode) g_round_trace.kmark(l, 1, stream_);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (verify_mode) g_round_trace.kmark(l, 2, stream_);
        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (batch <= 8u) {
                if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                                   d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                                   batch, stream_, err, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!q6_proj(lw.gdn_qkv, d_b_mixed_, gdn_conv_in)) return false;
                if (!q6_proj(lw.gdn_z, d_b_mixed_, d_b_tmp4096_)) return false;
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b,
                                                   d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                   d_b_small_a_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                                   d_b_small_b_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                                   b, S::kGdnValHeads, S::kHiddenSize, stream_, err)) {
                        return false;
                    }
                }
            }

            if (verify_mode) g_round_trace.kmark(l, 3, stream_);
            if (l == 0u && lg_l0_late && !lg_capturing_) {
                (void) cuda_stream_query_ready(stream_);  // the eager head starts now; capture the rest meanwhile
                if (!layer_graph_begin(0u, err)) return false;
            }
            // Stage 4 R4: Immutable GDN conv history during verify_mode (pre-conv QKV saved in d_verify_gdn_conv_in_,
            // exact commit runs once after accept — eliminates 21 MiB small-state snapshot ring!)
            float* qkv_base = (verify_mode && d_verify_gdn_qkv_ != nullptr)
                ? (d_verify_gdn_qkv_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_xn_;      // [batch, 8192] free during GDN attention!
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_a_; // overwritten in-place after alpha read
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_b_; // overwritten in-place after beta_in read

            if (fuse_v2) {
                if (!dflash2_kernels::gdn_conv_silu_preprocess_window(
                        d_gdn_conv_hist_[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                        d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                        batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                        eps, stream_, err, /*write_hist=*/!verify_mode, branch_split, tree)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_conv_silu_window(d_gdn_conv_hist_[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                                                   batch, S::kGdnQkvDim,
                                                   nullptr, 0, 0,
                                                   stream_, err, /*write_hist=*/!verify_mode, branch_split, tree)) {
                    return false;
                }
                if (!kernels::gdn_preprocess_window(qkv_base, d_b_small_a_, d_b_small_b_,
                                                    lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                                                    batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                                    eps, stream_, err)) {
                    return false;
                }
            }
            if (verify_mode) g_round_trace.kmark(l, 4, stream_);
            // ReplaySSM immutable verify: read d_gdn_state_[g] without writing back during verify_mode
            // (zero GDDR7 write traffic; exact commit happens once after accept!).
            // Phase 9B: zero-barrier FP16 transposed state by default (EXTENSA_GDN_STATE_FP32=1 selects FP32 fallback).
            if (gdn_state_fp16_) {
                // sm_61 (EXTENSA_GDN_Q8_FUSE, default on): the norm-gate kernel also writes the int8 form of its
                // output for the gdn_out Q6 GEMV, which then skips its quantize launch (same bytes).
                static ::extensa::EnvOnce kEnv_gdn_q8_fuse{"EXTENSA_GDN_Q8_FUSE"};
                const char* gq = kEnv_gdn_q8_fuse.get();
                const bool gdn_q8 = blas_.is_sm61() && batch >= 2u && batch <= 8u &&
                                    !(gq != nullptr && gq[0] != '\0' && std::atoi(gq) == 0);
                uint8_t* gq8 = nullptr;
                int32_t* gs16 = nullptr;
                float* gsc = nullptr;
                bool gq8_written = false;
                if (gdn_q8) {
                    std::string q8_err;
                    if (!ops::sm61_q8q6_prequant_target(batch, S::kGdnValHeads * S::kGdnHeadDim, gq8, gs16, gsc, q8_err)) {
                        gq8 = nullptr;
                        gs16 = nullptr;
                        gsc = nullptr;
                    }
                }
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                       qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                       batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                       d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                       d_b_hc_gate_, branch_split, tree, gq8, gs16, gsc, &gq8_written)) {
                    return false;
                }
                if (gq8_written) ops::sm61_q8_prequant_mark(d_b_tmp4096_, batch, S::kGdnValHeads * S::kGdnHeadDim, 1u);
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                   qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                   batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                   d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                   d_b_hc_gate_, branch_split, tree)) {
                    return false;
                }
            }
            if (verify_mode) g_round_trace.kmark(l, 5, stream_);
            if (!q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_)) return false;
            if (verify_mode) g_round_trace.kmark(l, 6, stream_);
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (batched prep + batched indexer append + batched dense GQA window when <= budget!)
            prof_start();
            if (batch <= 8u) {
                if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                   d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                                   batch, stream_, err, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!q6_proj(lw.qsa_q, d_b_mixed_, d_b_tmp8192_)) return false;
                if (!q6_proj(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_)) return false;
                if (!q6_proj(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_)) return false;
                if (!q6_proj(lw.idx_qk, d_b_mixed_, d_b_tmp512_)) return false;
            }

            if (verify_mode) g_round_trace.kmark(l, 7, stream_);
            // Reuse d_b_hc_gate_ (32 x 8192 free during QSA!) to store batched q_out [batch, 4096]
            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                      stream_, err, kv, branch_split, rope_delta_, d_mrope_pos3d_all, tree)) {
                return false;
            }
            if (verify_mode) g_round_trace.kmark(l, 8, stream_);
            float* save_idx_k = (verify_mode && (branch_split > 0u || tree.has_branch()) && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_idx) * kMaxVerifyWindow * S::kIdxHeadDim)
                : nullptr;
            if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                      base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, w_->config.rope_theta,
                                                      verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                      idx_tail_snap_stride_bytes_, idx_tail_off_[qsa_idx],
                                                      stream_, err, kv, branch_split, save_idx_k,
                                                      rope_delta_, d_mrope_pos3d_all, tree)) {
                return false;
            }

            if (verify_mode) g_round_trace.kmark(l, 9, stream_);
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            // Reuse free d_logits_ (1.98M floats when drafter active, 248K otherwise) for full 26-SM Split-KV wave fill!
            float* qsa_split_buf = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
            const uint32_t chunk_split_floats = (d_logits_ != nullptr)
                ? (static_cast<uint32_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize)
                : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
            if (base_pos + static_cast<int32_t>(batch) <= budget) {
                // Fast batched causal GQA across all `batch` tokens (TC Split-KV via free d_logits_!).
                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                               static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats, tree)) {
                    return false;
                }
            } else if (batch <= kMaxVerifyWindow) {
                // Fast batched sparse QSA (> 2048 context): 26-SM FP8-TC indexer + multi-CTA radix + TC Split-KV!
                const uint32_t scores_stride = (static_cast<uint32_t>(base_pos) + batch) / S::kIdxCompressRatio + 16u;
                void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                                     kernels::qsa_radix_par_scratch_bytes(8u))
                                        ? static_cast<void*>(qsa_split_buf)
                                        : nullptr;
                if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                        d_idx_scores_, scores_stride, d_idx_cells_,
                                                        base_pos, batch, budget,
                                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                        eps, w_->config.rope_theta, stream_, err, kv, branch_split,
                                                        rope_delta_, d_mrope_pos3d_all, false, false, par_scratch, tree)) {
                    return false;
                }
                if (verify_mode) g_round_trace.kmark(l, 10, stream_);
                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_idx_cells_, batch * static_cast<uint32_t>(budget),
                                               false, static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err,
                                                             d_idx_cells_, budget, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats, tree)) {
                    return false;
                }
            } else {
                // Sparse indexer path (> 2048 context): exact per-token top-K block selection + GQA
                void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                                     kernels::qsa_radix_par_scratch_bytes(1u))
                                        ? static_cast<void*>(qsa_split_buf)
                                        : nullptr;
                for (uint32_t t = 0; t < batch; ++t) {
                    const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
                    const int32_t seq_len = cur_pos + 1;
                    const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
                    const float* q_t = d_b_hc_gate_ + t * S::kQsaQDim;
                    const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
                    const int32_t* sel_ptr = nullptr;
                    int32_t n_cells = seq_len;
                    if (seq_len > budget) {
                        if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, nullptr,
                                                         d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                         S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                         eps, w_->config.rope_theta, stream_, err, kv,
                                                         rope_delta_, d_mrope_pos3d_all, par_scratch))
                            return false;
                        const int32_t tail_len = seq_len & 3;
                        const int32_t need_blocks = (budget - tail_len) >> 2;
                        n_cells = (need_blocks << 2) + tail_len;
                        sel_ptr = d_idx_cells_;
                    }
                    if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                                   sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                                   false, static_cast<uint32_t>(cur_pos), err))
                        return false;
                    if (!kernels::qsa_gqa_decode_i8_gated(q_t, nullptr, nullptr, nullptr, nullptr,
                                                          qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                          S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                          qsa_split_buf, chunk_split_floats))
                        return false;
                }
            }
            if (verify_mode) g_round_trace.kmark(l, 11, stream_);
            if (!q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_)) return false;
            if (verify_mode) g_round_trace.kmark(l, 12, stream_);
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention HC Write + MLP HC RMSNorm (+ inline block_inject under EXTENSA_FUSE_ROUTER_HC=1) + Fused MLP HC Read!
        uint16_t* mlp_mixed_f16 = (!blas_.is_sm61() && batch <= 8u) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        const bool fuse_mlp_inj = kernels::fuse_router_hc_enabled() && batch <= 8u && lw.mlp_hc.block_inject != nullptr;
        // sm_61 has no clusters, so the fused form is 2 launches (norm, then inject); run the inject in the HC down
        // kernel's extra CTAs instead, in the same order (EXTENSA_HC_MLP_INJ_DOWN=0 restores the 2 launches).
        static const bool mlp_inj_down_on = []() {
            const char* e = std::getenv("EXTENSA_HC_MLP_INJ_DOWN");
            return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
        }();
        const bool mlp_inj_down = fuse_mlp_inj && blas_.is_sm61() && mlp_inj_down_on && !lw.mlp_hc.down.is_nvfp4() &&
                                  !lw.mlp_hc.up.is_nvfp4() && !lw.mlp_hc.up.is_q6_256();
        if (fuse_mlp_inj && !mlp_inj_down) {
            if (!kernels::gr_post_residual_rmsnorm_inject(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                          d_b_xn_, lw.mlp_hc.block_inject, d_b_hc_inject_,
                                                          S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
        } else {
            // sm_61 (EXTENSA_HC_Q8_FUSE, default on): the norm also writes xn's int8 form for the HC down read next.
            static ::extensa::EnvOnce kEnv_hc_q8_fuse{"EXTENSA_HC_Q8_FUSE"};
            const char* hq = kEnv_hc_q8_fuse.get();
            const bool hc_q8 = blas_.is_sm61() && mlp_inj_down && batch >= 2u && batch <= 8u &&
                               !(hq != nullptr && hq[0] != '\0' && std::atoi(hq) == 0);
            uint8_t* hq8 = nullptr;
            int32_t* hs16 = nullptr;
            float* hsc = nullptr;
            if (hc_q8) {
                std::string q8_err;
                if (!ops::sm61_q8q6_prequant_target(batch, S::kHcCount * S::kHiddenSize, hq8, hs16, hsc, q8_err)) {
                    hq8 = nullptr;
                    hs16 = nullptr;
                    hsc = nullptr;
                }
            }
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                   d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch,
                                                   nullptr, hq8, hs16, hsc))
                return false;
            if (hq8 != nullptr) ops::sm61_q8_prequant_mark(d_b_xn_, batch, S::kHcCount * S::kHiddenSize, 1u);
        }
        if (verify_mode) g_round_trace.kmark(l, 13, stream_);
        // sm_61 (EXTENSA_Q8PKT_FOLD=1, opt-in): the HC up/mix kernel also writes the CPU-expert Q8_16 activation
        // packet into the mapped host buffer, so the MoE step needs no copy_stream_ quantize + D2H (same bytes).
        static const bool q8pkt_fold_on = []() {  // opt-in: +1.8% round time at W6 in the fixed-window A/B
            const char* e = std::getenv("EXTENSA_Q8PKT_FOLD");
            return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
        }();
        uint8_t* q8pkt_dev = (q8pkt_fold_on && verify_mode && blas_.is_sm61() && batch >= 1u && batch <= 8u &&
                              cache_policy_v2_ && d_pinned_map_ != nullptr && h_b_q8_pkt_ != nullptr &&
                              d_b_q8_pkt_ != nullptr && overlap_q8_router_enabled())
                                 ? static_cast<uint8_t*>(pinned_dev(h_b_q8_pkt_))
                                 : nullptr;
        bool q8pkt_written = false;
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err, /*xn_ready=*/true, mlp_mixed_f16,
                                       /*inject_ready=*/fuse_mlp_inj && !mlp_inj_down, /*inject_std_order=*/mlp_inj_down,
                                       q8pkt_dev, &q8pkt_written))
            return false;
        q8pkt_folded_ = q8pkt_written;
        prof_end(stats_.prof_hc_ms);
        if (verify_mode) g_round_trace.kmark(l, 14, stream_);

        // Legacy synchronous PLE NVMe fetch between Layer 0 attn and MoE (skipped when early async PLE is in flight;
        // reaped cleanly at Layer 1 right before PLE consumption so Layer 0 MoE overlaps NVMe I/O!).
        if (l == 0 && !ple_async_submitted) {
            if (!ensure_ple_batch_ready()) return false;
        }
        }

        // Batched MoE (grouped GPU hits + grouped CPU misses)
        const bool defer_combine = (fuse_v2 && fused_moe_combine_enabled() && !(profile_ && verify_mode));
        tl_pending_moe_combine = PendingMoeCombine{};
        tl_pending_moe_combine.owner = this;
        tl_pending_moe_combine.defer_combine = defer_combine;
        prof_start();
        if (!resolve_and_run_moe_batch(l, batch, err, verify_mode, use_decode_graph, (!blas_.is_sm61() && batch <= 8u))) return false;
        if (lg_capturing_ && lg_layer_ == l && !layer_graph_end_launch(err)) return false;  // (a capture of l+1 runs on)
        prof_end(stats_.prof_moe_gpu_ms);

        // Phase 9C: Record ev_promo_wait_ immediately after Layer 39 MoE finishes on stream_, then launch
        // final_hc_mixer + lm_head BEFORE host victim planning & batched DMA so planning is 100% off the critical path!
        if (l + 1u == S::kNumLayers && verify_mode) {
            if (!cuda_event_record(ev_promo_wait_, stream_, err)) return false;
            promo_wait_recorded_ = true;
        }

        // Fused MoE Combine + MLP HC Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        const PendingMoeCombine comb = tl_pending_moe_combine;
        tl_pending_moe_combine = {};
        if (comb.owner == this && comb.valid) {
            const float* next_gamma = nullptr;
            if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                next_gamma = w_->layers[l + 1u].attn_hc.hc_norm;
                attn_xn_ready = true;
            } else if (l + 1u == S::kNumLayers && verify_mode) {
                next_gamma = w_->final_hc_mixer.hc_norm;
                attn_xn_ready = true;
            } else {
                attn_xn_ready = false;
            }
            // EXTENSA_EXACT_CHECK=1: the two-launch combine (as with EXTENSA_FUSED_COMBINE=0) on copies of R and the
            // routed sum; R and xn compared word by word with the fused kernel's output below.
            float* sh_R = nullptr;
            float* sh_xn = nullptr;
            if (ops::debug_exact_check_enabled() && batch <= 8u) {
                static uint8_t* sh = nullptr;
                static bool sh_tried = false;
                if (!sh_tried) {
                    sh_tried = true;
                    sh = static_cast<uint8_t*>(ops::debug_pool_alloc(576u << 10));
                }
                if (sh != nullptr) {
                    sh_R = reinterpret_cast<float*>(sh);
                    float* sh_bo = reinterpret_cast<float*>(sh + (256u << 10));
                    sh_xn = reinterpret_cast<float*>(sh + (320u << 10));
                    const uint64_t r_bytes = static_cast<uint64_t>(batch) * S::kHcCount * S::kHiddenSize * sizeof(float);
                    const uint64_t b_bytes = static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float);
                    if (!cuda_copy_d2d_async(sh_R, d_b_R_, r_bytes, stream_, err)) return false;
                    if (!cuda_copy_d2d_async(sh_bo, d_b_block_out_, b_bytes, stream_, err)) return false;
                    if (comb.has_cpu_mask != 0u && comb.cpu_out_f16) {
                        if (!kernels::add_gated_shared_batch_f16_cpu(sh_bo, d_b_tmp2048_, d_b_small_b_,
                                                                     reinterpret_cast<const uint16_t*>(d_b_tmp8192_),
                                                                     comb.has_gpu_mask, comb.has_cpu_mask, S::kHiddenSize,
                                                                     batch, stream_, err))
                            return false;
                    } else if (!kernels::add_gated_shared_batch(sh_bo, d_b_tmp2048_, d_b_small_b_,
                                                                comb.has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                                                comb.has_gpu_mask, comb.has_cpu_mask, S::kHiddenSize,
                                                                batch, stream_, err)) {
                        return false;
                    }
                    if (next_gamma != nullptr) {
                        if (!kernels::gr_post_residual_rmsnorm(sh_R, sh_bo, d_b_hc_inject_, next_gamma, sh_xn,
                                                               S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                            return false;
                    } else if (!kernels::gr_post_residual(sh_R, sh_bo, d_b_hc_inject_, S::kHiddenSize, S::kHcCount,
                                                          stream_, err, batch)) {
                        return false;
                    }
                }
            }
            if (!dflash2_kernels::moe_combine_post_residual_rmsnorm(
                    d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                    comb.has_cpu_mask ? static_cast<const void*>(d_b_tmp8192_) : nullptr,
                    comb.has_gpu_mask, comb.has_cpu_mask, d_b_hc_inject_,
                    next_gamma, next_gamma ? d_b_xn_ : nullptr,
                    S::kHiddenSize, S::kHcCount, eps, batch, stream_, err, comb.cpu_out_f16)) {
                return false;
            }
            if (sh_R != nullptr) {
                const uint32_t r_words = batch * S::kHcCount * S::kHiddenSize;
                ops::debug_cmp_words(sh_R, d_b_R_, r_words, stream_);
                if (next_gamma != nullptr) ops::debug_cmp_words(sh_xn, d_b_xn_, r_words, stream_);
            }
        } else if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && verify_mode) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_b_R_, d_b_block_out_, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err, batch))
                return false;
            attn_xn_ready = false;
        }
        if (lg_capturing_ && lg_layer_ == kLgSlotTail && !layer_graph_end_launch(err)) return false;
        prof_end(stats_.prof_hc_ms);
        // EXTENSA_PROMO_GATE: issue the next deferred promotion copies now that this layer's CPU experts are done.
        if (verify_mode && promo_deferred_pos_ < promo_deferred_.size()) {
            if (!promo_submit_gated(l, /*all=*/false, err)) return false;
        }

        // Fallback tap if target_layer_ids includes the final layer
        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (verify_mode && promo_deferred_pos_ < promo_deferred_.size()) {
        if (!promo_submit_gated(S::kNumLayers - 1u, /*all=*/false, err)) return false;
    }
    if (verify_mode) {
        // Compute exact Q6_32 lm_head for ALL `batch` verify rows in ONE weight read!
        // Phase 9A: Bit-exact screened lm_head reads ONLY hi4+gs (68% of bytes) and rescores survivors in exact FP16-TC order!
        // Reuses free d_logits_ (7.58 MiB when drafter active) as zero-extra-VRAM screen scratch (~5.20 MiB max).
        (void) greedy_verify;
        g_round_trace.gpu(RoundTrace::kLm0, stream_);
        prof_start();
        const bool lm_cap = (lm_g_on && !lg_capturing_);
        if (lm_cap) {
            (void) cuda_stream_query_ready(stream_);  // submit layer 39's eager work ahead of the capture
            if (!layer_graph_begin(kLgSlotLmHead, err)) return false;
        }
        if (!run_hyper_conn_read_batch(w_->final_hc_mixer, batch, /*has_inject=*/false, err, attn_xn_ready)) return false;
        const bool can_screen = (ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head) &&
                                 w_->lm_head.bf16_ref == nullptr && d_logits_ != nullptr && drafter_ != nullptr);
        if (verify_argmax_out_dev != nullptr && batch <= kMaxVerifyWindow) {
            if (can_screen) {
                if (!ops::gemv_q6_lmhead_screened_argmax_batch(w_->lm_head, d_b_mixed_, batch,
                                                               d_logits_, verify_argmax_out_dev, stream_, err)) {
                    return false;
                }
            } else {
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_q6_lmhead_argmax_batch(w_->lm_head,
                                                          d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          b, d_b_tmp8192_, verify_argmax_out_dev + off, stream_, err)) {
                        return false;
                    }
                }
            }
        } else if (verify_topk_ids_dev != nullptr && verify_topk_vals_dev != nullptr &&
                   verify_topk_k > 0u && verify_topk_k <= 64u && batch <= kMaxLogitsRows) {
            if (ops::lmhead_cluster_enabled() && lmhead_cluster_idx_.valid() &&
                lmhead_cluster_scratch_vram_.base() != nullptr && w_->lm_head.bf16_ref == nullptr) {
                if (!ops::gemv_q6_lmhead_clustered_topk_batch(w_->lm_head, lmhead_cluster_idx_, d_b_mixed_, batch,
                                                              verify_topk_k, lmhead_cluster_scratch_vram_.base(),
                                                              verify_topk_ids_dev, verify_topk_vals_dev,
                                                              stream_, err)) {
                    return false;
                }
            } else if (can_screen && ops::screened_lmhead_topk_enabled()) {
                if (!ops::gemv_q6_lmhead_screened_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k,
                                                             d_logits_, verify_topk_ids_dev, verify_topk_vals_dev,
                                                             stream_, err)) {
                    return false;
                }
            } else if (!ops::gemv_q6_lmhead_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k, d_b_tmp8192_,
                                                       verify_topk_ids_dev, verify_topk_vals_dev, stream_, err)) {
                return false;
            }
        } else {
            if (!ops::gemv_q6_batch(w_->lm_head, d_b_mixed_, d_logits_, batch, stream_, err)) return false;
        }
        if (lm_cap && lg_capturing_ && lg_layer_ == kLgSlotLmHead && !layer_graph_end_launch(err)) return false;
        prof_end(stats_.prof_lm_head_ms);
        g_round_trace.gpu(RoundTrace::kLm1, stream_);
        // Phase 9C: Off-path promotion planning + batched DMA submission while GPU runs lm_head + DFlash2::draft()!
        if (!flush_round_promotions(err)) return false;
    } else {
        if (drafter_) {
            if (!drafter_->commit(batch, base_pos, stream_, err)) return false;
        }
        if (compute_last_logits) {
            const float* last_R = d_b_R_ + (batch - 1u) * S::kHcStreamDim;
            const auto& hc = w_->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
            if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
            if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        }
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    for (uint32_t t = 0; t < batch; ++t) history_tokens_.push_back(token_ids[t]);
    if (!verify_mode) ngram_index_range(old_hist, history_tokens_.size());
    stats_.tokens_processed += batch;
    return true;
}

bool Qwen4Engine::rollback_verify_state(uint32_t accepted,
                                        int32_t base_pos,
                                        int32_t base_prev1,
                                        int32_t base_prev2,
                                        size_t base_hist_size,
                                        const int32_t* verify_ids,
                                        void* target_stream,
                                        std::string& err) {
    // 1. Pre-verify 30-layer GDN states, GDN conv histories, and PLE history are immutable & committed directly!
    // 2. Restore ONLY the 15 KB QSA idx_tail from post-(accepted-1) snapshot (~0.001 ms!)
    if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[accepted - 1u], idx_tail_total_bytes_,
                             target_stream, err))
        return false;

    // 3. Rewind host position, history & n-gram predecessors
    pos_ = base_pos + static_cast<int32_t>(accepted);
    history_tokens_.resize(base_hist_size + accepted);
    prev_tok1_ = base_prev1;
    prev_tok2_ = base_prev2;
    for (uint32_t t = 0; t < accepted; ++t) {
        prev_tok2_ = prev_tok1_;
        prev_tok1_ = verify_ids[t];
    }
    return true;
}

// EXTENSA_DET_TRACE helper: FNV-1a of a device buffer after a stream sync.
bool Qwen4Engine::det_hash_dev(const void* d, size_t bytes, uint64_t& h, std::string& err) {
    static std::vector<uint8_t> buf;
    buf.resize(bytes);
    if (!cuda_stream_sync(stream_, err)) return false;
    if (!cuda_copy_d2h_async(buf.data(), d, bytes, stream_, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;
    h = det_fnv(buf.data(), bytes);
    return true;
}

// skip-eval teacher forcing: verify-mode forward of `batch` given tokens, then the linear full-accept commit that
// speculative_step() runs after a verify (GDN states, conv and PLE histories). Logits of every row stay in d_logits_.
bool Qwen4Engine::verify_forward_rows(const int32_t* token_ids, uint32_t batch, std::string& err) {
    using S = Qwen4A3BShape;
    if (batch < 2u || batch > kMaxLogitsRows) {
        err = "verify_forward_rows: batch must be 2..8";
        return false;
    }
    if (!forward_chunk(token_ids, batch, /*compute_last_logits=*/true, err, /*verify_mode=*/true)) return false;
    const uint32_t accepted = batch;
    if (!cuda_event_record(ev_commit_fork_, stream_, err)) return false;
    if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return false;
    if (gdn_state_fp16_) {
        if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
            if (!kernels::gdn_commit_all_layers_f16_inline(
                    reinterpret_cast<uint16_t*>(d_state_base_), gdn_state_layer_stride_elems_, d_verify_gdn_conv_in_,
                    d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_, d_gdn_conv_w_ptrs_, d_verify_gdn_gate_,
                    d_verify_gdn_beta_, S::kNumGdnLayers, kMaxVerifyWindow, accepted, S::kGdnQkvDim, S::kGdnKeyDim,
                    S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps, commit_stream_, err, 0u, 0ull)) {
                return false;
            }
        } else if (!kernels::gdn_commit_all_layers_f16(reinterpret_cast<uint16_t*>(d_state_base_),
                                                       gdn_state_layer_stride_elems_, d_verify_gdn_qkv_,
                                                       d_verify_gdn_gate_, d_verify_gdn_beta_, S::kNumGdnLayers,
                                                       kMaxVerifyWindow, accepted, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err, 0u, 0ull)) {
            return false;
        }
    } else {
        if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
            if (!kernels::gdn_commit_all_layers_inline(
                    reinterpret_cast<float*>(d_state_base_), gdn_state_layer_stride_elems_, d_verify_gdn_conv_in_,
                    d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_, d_gdn_conv_w_ptrs_, d_verify_gdn_gate_,
                    d_verify_gdn_beta_, S::kNumGdnLayers, kMaxVerifyWindow, accepted, S::kGdnQkvDim, S::kGdnKeyDim,
                    S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps, commit_stream_, err, 0u, 0ull)) {
                return false;
            }
        } else if (!kernels::gdn_commit_all_layers(reinterpret_cast<float*>(d_state_base_), gdn_state_layer_stride_elems_,
                                                   d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                   S::kNumGdnLayers, kMaxVerifyWindow, accepted, S::kGdnQkvDim,
                                                   S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err,
                                                   0u, 0ull)) {
            return false;
        }
    }
    if (!kernels::gdn_commit_conv_hist_all_layers(d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_,
                                                  d_verify_gdn_conv_in_, S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                  S::kGdnQkvDim, commit_stream_, err, 0u, 0ull)) {
        return false;
    }
    if (!kernels::ple_commit_hist_window(d_ple_hist_, d_verify_ple_norm_, accepted, S::kHcStreamDim, commit_stream_, err,
                                         0u, 0ull)) {
        return false;
    }
    if (!cuda_stream_sync(commit_stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::speculative_step(int32_t anchor_tok,
                                   uint32_t max_new_tokens,
                                   const SamplingParams& params,
                                   const std::vector<int32_t>& recent_tokens,
                                   std::vector<int32_t>& out_tokens,
                                   std::string& err,
                                   server::JsonGrammarRunner* grammar,
                                   server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;
    const auto t_entry = Clock::now();
    out_tokens.clear();
    if (max_new_tokens == 0) return true;
    // Verify-result transfers bypass the copy engine when the pinned block is mapped (EXTENSA_ZC_SMALL=0 disables):
    // a copy-engine D2H here queues behind the round's expert-promotion DMA. Sizes round up to 16 B inside the slots.
    auto small_d2h = [&](void* dst_host, const void* src_dev, uint64_t bytes) -> bool {
        if (d_pinned_map_ != nullptr) {
            return dflash2_kernels::copy_bytes_kernel(pinned_dev(dst_host), src_dev, (bytes + 15u) & ~15ull, stream_, err);
        }
        return cuda_copy_d2h_async(dst_host, src_dev, bytes, stream_, err);
    };
    auto small_h2d = [&](void* dst_dev, const void* src_host, uint64_t bytes) -> bool {
        if (d_pinned_map_ != nullptr) {
            return dflash2_kernels::copy_bytes_kernel(dst_dev, pinned_dev(src_host), (bytes + 15u) & ~15ull, stream_, err);
        }
        return cuda_copy_h2d_async(dst_dev, src_host, bytes, stream_, err);
    };

    // Cross-request suffix cache lifecycle: flush previous request's generated output on reset/rewind.
    if (suffix_req_last_pos_ >= 0 && pos_ < suffix_req_last_pos_ && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }
    if (suffix_req_buf_.empty() && anchor_tok >= 0 &&
        anchor_tok != S::kEosTokenId && anchor_tok != S::kEotTokenId) {
        suffix_req_buf_.push_back(anchor_tok);
    }

    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    const bool constrained_active = grammar_active || tc_active;
    int32_t wait_think_end = -1;
    if (grammar != nullptr && !grammar->is_active()) {
        wait_think_end = grammar->activate_after_tok();
    } else if (tool_choice != nullptr && !tool_choice->is_active() && tool_choice->is_constraining()) {
        wait_think_end = tool_choice->activate_after_tok();
    }

    // If structured JSON schema just finished on `anchor_tok`, terminate immediately with EOS (0 ms!).
    if (grammar_active && grammar->is_complete()) {
        out_tokens.push_back(S::kEosTokenId);
        return true;
    }

    // Fallback to single-token decode if no drafter, only 1 token left, or near context limit
    if (!has_drafter() || max_new_tokens <= 1u || pos_ + 2 > static_cast<int32_t>(max_ctx_)) {
        if (!forward_token(anchor_tok, /*compute_logits=*/true, err)) return false;
        int32_t next_tok = -1;
        if (!sample_next(params, recent_tokens, next_tok, err, grammar, tool_choice)) return false;
        out_tokens.push_back(next_tok);
        return true;
    }

    const uint32_t B = std::min<uint32_t>(drafter_->block_size(), spec_window_);
    const uint32_t rem_ctx = static_cast<uint32_t>(max_ctx_ - static_cast<uint32_t>(pos_));
    const uint32_t max_V = std::min<uint32_t>({B, max_new_tokens, rem_ctx});
    if (g_round_trace.get() != nullptr) {
        g_round_trace.harvest(S::kNumLayers);
        g_round_trace.active = true;
        g_round_trace.t0 = Clock::now();
        for (auto& v : g_round_trace.h) v = -1.0;
        for (auto& v : g_round_trace.x) v = -1.0;
        g_round_trace.x[0] = (g_round_trace.t_end_abs.time_since_epoch().count() != 0)
                                 ? std::chrono::duration<double, std::micro>(t_entry - g_round_trace.t_end_abs).count()
                                 : -1.0;
        g_round_trace.x[1] = std::chrono::duration<double, std::micro>(g_round_trace.t0 - t_entry).count();
        g_round_trace.env0 = ::extensa::env_uncached_reads().load(std::memory_order_relaxed);
        g_round_trace.rw_us = g_round_trace.cpu_us = g_round_trace.ple_us = g_round_trace.l0_rw_us = 0.0;
        for (auto& row : g_round_trace.lh) for (auto& v : row) v = -1.0f;
        g_round_trace.q8w_us = 0.0;
        g_round_trace.umiss = g_round_trace.lmiss = 0u;
        g_round_trace.ple_reads0 = stats_.ple_ssd_reads;
        g_round_trace.ple_hits0 = stats_.ple_ram_hits;
        g_round_trace.ple_io0 = stats_.ple_io_ms;
        g_round_trace.promos0 = stats_.round_promos_launched;
        g_round_trace.ev0 = stats_.expert_evictions;
        g_round_trace.tp0 = stats_.tail_promos;
        g_round_trace.pf0 = compat::process_page_fault_count();
        g_round_trace.utail = 0u;
        start_tail_sampler(w_->pinned_experts, g_round_trace.tbase);
        g_round_trace.gpu(RoundTrace::kD0, stream_);
    }

    // 1. Grammar/ToolChoice Forced Speculation (0.00 ms draft!) OR Stage 6A O(1) Online Suffix Automaton (SAM)
    //    + Cross-Request Suffix Cache (EXTENSA_SUFFIX_CACHE=1 default, strictly lossless at T=0 and T>0!)
    int32_t draft_ids[kMaxVerifyWindow]{};
    float draft_probs[kMaxVerifyWindow]{};
    float draft_conf[kMaxVerifyWindow]{};
    float draft_conf_exp[kMaxVerifyWindow]{};
    int32_t sam_alt_ids[kMaxVerifyWindow]{};
    uint32_t sam_alt_len = 0u;
    uint32_t V = max_V;
    uint32_t trace_v_rule = 0u;  // EXTENSA_SPEC_TRACE: window the active rule chose
    bool w_cycle_round = false;  // EXTENSA_SPEC_W_CYCLE forced this round's window
    int w_cycle_kind = 0;        // 1 = cycle window, 2 = full window (EXTENSA_SPEC_W_FULL_START)
    float diag_lin_t2 = -1.0f, diag_lin_t8 = -1.0f;  // EXTENSA_ROUND_TRACE C line: cost model t(2), t(8) at decision
    float trace_calq[kSpecTraceSlots]{};
    float trace_cm[3]{};
    SpecTraceRound trace_x{};  // EXTENSA_SPEC_TRACE: draft-time extras (tok, ml, top1, ent)
    bool ngram_hit = false;
    bool sam_skip_used = false;
    bool suffix_cache_used = false;
    CrossRequestSuffixCache::Proposal suffix_prop{};
    uint32_t grammar_forced_tail_start = kMaxVerifyWindow;
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool tree_spec_enabled = !constrained_active;
    if (!constrained_active) {
        static ::extensa::EnvOnce kEnv_tree_spec{"EXTENSA_TREE_SPEC"};
        if (const char* env_ts = kEnv_tree_spec.get()) {
            tree_spec_enabled = (std::atoi(env_ts) != 0);
        }
    }
    if (grammar_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = grammar->forced_draft_tokens(max_forced);
        bool forced_completes = false;
        if (!forced.empty()) {
            auto sim = grammar->state();
            for (int32_t fid : forced) (void) grammar->advance_state(sim, fid);
            forced_completes = sim.is_complete();
        }
        // Skip DFlash2 (0.00ms draft!) when >=2 tokens are schema-forced or forced span closes the JSON!
        // For a single forced delimiter (e.g. `"`), let DFlash2 draft the whole value following it too.
        if (forced.size() >= 2u || forced_completes) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    } else if (tc_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = tool_choice->forced_draft_tokens(max_forced);
        if (!forced.empty()) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    }
    if (!ngram_hit && !constrained_active && !has_rep_pen && max_V >= 4u && history_tokens_.size() >= 12u) {
        const size_t n = history_tokens_.size();
        const bool is_stoch_req = (params.temperature > 0.0f);
        const bool sam_skip_on = SamSkipController::env_enabled();
        const uint32_t sam_min_match = SamSkipController::env_min_match();
        const bool sam_min_explicit = SamSkipController::env_min_match_explicit();
        auto& sam_ctrl = drafter_->sam_skip(is_stoch_req);
        if (sam_ctrl.prompt_len == 0u) sam_ctrl.prompt_len = n;
        int32_t match_pos = -1;
        uint32_t match_len = 0u;
        if (sam_query_longest_suffix(anchor_tok, match_pos, match_len) && match_pos >= 0) {
            const size_t i = static_cast<size_t>(match_pos);
            // Phase 14B: Adaptive SAM-Skip DFlash2 (EXTENSA_SAM_SKIP_DRAFT=1/0, default 1;
            // EXTENSA_SAM_SKIP_MIN_MATCH, default 5). Skips the entire DFlash2 GPU draft launch on
            // high-confidence verbatim matches (staying <= V=8 Blackwell TC sweet spot by default,
            // escalating to V<=16 on proven full-window copy streaks) and backs off immediately to
            // hybrid DFlash2+SAM Branch B if recent SAM-skip acceptance drops below 50%.
            const bool from_prompt = (i < sam_ctrl.prompt_len);
            if (sam_skip_on && sam_ctrl.should_skip(match_len, sam_min_match, is_stoch_req, n, sam_min_explicit, from_prompt)) {
                const uint32_t min_take = 3u;
                const uint32_t base_cap = is_stoch_req
                    ? std::min<uint32_t>(max_V, kMaxLogitsRows)
                    : max_V;
                const uint32_t target_cap = sam_ctrl.max_skip_verify_window(
                    match_len, sam_min_match, is_stoch_req, base_cap, kMaxVerifyWindow, from_prompt);
                const uint32_t sam_cap = std::min<uint32_t>({target_cap, max_new_tokens, rem_ctx});
                if (sam_cap >= min_take + 1u && i + min_take < n) {
                    const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(sam_cap - 1u, n - 1u - i));
                    uint32_t take = 0u;
                    for (uint32_t k = 0u; k < avail; ++k) {
                        const int32_t cand = history_tokens_[i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        draft_ids[take++] = cand;
                    }
                    if (take >= min_take) {
                        V = take + 1u;
                        // Phase 10A tile-stair snap: never cross the N=8 FP16 TC tile stair for a single 9th token!
                        if (V == 9u && SpecCostModel::enabled()) {
                            V = 8u;
                        }
                        ngram_hit = true;
                        sam_skip_used = true;
                    }
                }
            }
            // Hybrid SAM + DFlash2 Dual-Branch: for 4-gram matches (or backed-off 5..7-gram matches on prose),
            // save SAM continuation as Branch B (capped to 3 tokens, trading low-value Branch A tail slots!).
            // Track B2: also enabled at T > 0 as a 100% lossless deterministic Sequoia child branch!
            if (!ngram_hit && (!is_stoch_req || stoch_kcand32_enabled()) && tree_spec_enabled && match_len >= 4u &&
                i + 2u < n) {
                const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(3u, n - 1u - i));
                for (uint32_t k = 0u; k < avail; ++k) {
                    const int32_t cand = history_tokens_[i + 1u + k];
                    if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    sam_alt_ids[sam_alt_len++] = cand;
                }
            }
        }
        // Wave 2: Shadow-View SAM (JSON-escaped write_file, unified diff +/- prefix stripping, degree 0..3 numeric progressions).
        // Preserves Wave 1's T>0 suffix hijack guard intact!
        if (!ngram_hit && sam_shadow_view_enabled() && drafter_ != nullptr && w_ != nullptr && !w_->model_dir.empty()) {
            shadow_presync_join();
            const auto* shadow_tok = drafter_->ensure_shadow_tokenizer(w_->model_dir);
            if (shadow_tok != nullptr) {
                const uint32_t shadow_max = std::min<uint32_t>(
                    {is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : kMaxVerifyWindow,
                     max_new_tokens, rem_ctx});
                const uint32_t max_out = (shadow_max > 1u) ? (shadow_max - 1u) : 0u;
                int32_t shadow_cand[kMaxVerifyWindow]{};
                if (max_out >= 3u) {
                    const auto sh_prop = drafter_->shadow_sam().propose_tokens(
                        history_tokens_.data(), n, anchor_tok, shadow_cand, max_out,
                        [shadow_tok](int32_t id) { return shadow_tok->decode_token(id); },
                        [shadow_tok](std::string_view sv) { return shadow_tok->encode(sv, /*allow_special=*/false); },
                        S::kEosTokenId, S::kEotTokenId, sam_ctrl.prompt_len);
                    if (sh_prop.kind != ShadowViewSam::MatchKind::None && sh_prop.count >= 2u) {
                        const uint32_t equiv_match_toks = std::max<uint32_t>(
                            sh_prop.count, sh_prop.match_bytes / 4u);
                        const bool stoch_shadow_ok =
                            !is_stoch_req ||
                            (sh_prop.match_bytes >= 32u && sh_prop.count >= 4u &&
                             (!suffix_stoch_guard_enabled() ||
                              static_cast<float>(sh_prop.count) * 0.70f >
                                  std::max(2.0f, drafter_->cost_model(true).expected_accepted_ema())));
                        if (sam_skip_on && sh_prop.count >= 3u && stoch_shadow_ok &&
                            sam_ctrl.should_skip(equiv_match_toks, sam_min_match, is_stoch_req, n,
                                                 sam_min_explicit, sh_prop.from_prompt)) {
                            const uint32_t base_cap = is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : max_V;
                            const uint32_t target_cap = sam_ctrl.max_skip_verify_window(
                                equiv_match_toks, sam_min_match, is_stoch_req, base_cap, kMaxVerifyWindow,
                                sh_prop.from_prompt);
                            const uint32_t take = std::min<uint32_t>(
                                sh_prop.count, std::min<uint32_t>({target_cap, max_new_tokens, rem_ctx}) - 1u);
                            if (take >= 3u) {
                                for (uint32_t k = 0u; k < take; ++k) draft_ids[k] = shadow_cand[k];
                                V = take + 1u;
                                if (V == 9u && SpecCostModel::enabled()) V = 8u;
                                ngram_hit = true;
                                sam_skip_used = true;
                            }
                        } else if (!ngram_hit && sam_alt_len == 0u && (!is_stoch_req || stoch_kcand32_enabled()) &&
                                   tree_spec_enabled) {
                            const uint32_t avail = std::min<uint32_t>(sh_prop.count, 3u);
                            for (uint32_t k = 0u; k < avail; ++k) sam_alt_ids[sam_alt_len++] = shadow_cand[k];
                        }
                    }
                }
            }
        }
    }
    g_round_trace.xm(2);

    // Cross-Request Suffix Cache (qwengine 2.0 4-way ring buffer, windows 8 & 4, EXTENSA_SUFFIX_CACHE=1):
    // Strictly lossless at both T=0 and T>0 (deterministic proposal verifies against exact target p(d)).
    if (!constrained_active && !has_rep_pen && max_V >= 4u && suffix_cache_.is_enabled()) {
        const size_t n = history_tokens_.size();
        const size_t tail_hist = std::min<size_t>(n, 127u);
        if (tail_hist + 1u >= CrossRequestSuffixCache::kWindows.back()) {
            int32_t suffix_ctx[128];
            for (size_t k = 0u; k < tail_hist; ++k) {
                suffix_ctx[k] = history_tokens_[n - tail_hist + k];
            }
            suffix_ctx[tail_hist] = anchor_tok;
            const bool is_stoch_req = (params.temperature > 0.0f);
            const uint32_t sc_cap = std::min<uint32_t>(
                {is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : kMaxVerifyWindow,
                 max_new_tokens, rem_ctx});
            const uint32_t max_out = (sc_cap > 1u) ? (sc_cap - 1u) : 0u;
            int32_t suffix_cand[kMaxVerifyWindow]{};
            if (max_out >= 3u) {
                suffix_prop = suffix_cache_.propose(
                    suffix_ctx, tail_hist + 1u, suffix_cand, max_out, S::kEosTokenId, S::kEotTokenId);
                const float df2_ema_acc = drafter_->cost_model(is_stoch_req).expected_accepted_ema();
                const bool suffix_beats_df2 =
                    (is_stoch_req && suffix_stoch_guard_enabled())
                        ? (suffix_prop.expected_accepted > std::max(2.0f, df2_ema_acc))
                        : (suffix_prop.match_len >= 8u || suffix_prop.expected_accepted >= 1.5f);
                if (!ngram_hit && suffix_prop.count >= 3u && suffix_beats_df2) {
                    const uint32_t take_cap =
                        (!is_stoch_req && suffix_prop.match_len >= 8u && suffix_prop.expected_accepted >= 5.0f)
                            ? max_out
                            : std::min<uint32_t>(max_out, max_V - 1u);
                    const uint32_t take = std::min<uint32_t>(suffix_prop.count, take_cap);
                    if (take >= 3u) {
                        for (uint32_t k = 0u; k < take; ++k) draft_ids[k] = suffix_cand[k];
                        V = take + 1u;
                        if (V == 9u && SpecCostModel::enabled()) V = 8u;
                        ngram_hit = true;
                        suffix_cache_used = true;
                    }
                } else if (!ngram_hit && sam_alt_len == 0u && suffix_prop.count >= 2u &&
                           (!is_stoch_req || stoch_kcand32_enabled()) && tree_spec_enabled) {
                    const uint32_t avail = std::min<uint32_t>(suffix_prop.count, 3u);
                    for (uint32_t k = 0u; k < avail; ++k) sam_alt_ids[sam_alt_len++] = suffix_cand[k];
                }
            }
        }
    }

    g_round_trace.xm(3);
    DraftPosDist draft_dists[kMaxDraftRows]{};
    bool has_stochastic_draft = false;
    bool gpu_stoch_used = false;
    int32_t pos0_alt_tok = -1;
    float pos0_alt_prob = 0.0f;
    double round_draft_ms = 0.0;
    DraftTreeConfig stoch_tree_cfg{};
    TreeSpecDesc stoch_tree{};
    const uint32_t eff_k_cfg = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? static_cast<uint32_t>(params.top_k)
                                   : 64u;

    // Pre-prepare sorted unique recent-token penalty counts ONCE for both draft q alignment and target p!
    std::vector<int32_t> base_pen_ids;
    std::vector<uint32_t> base_pen_counts;
    bool base_pen_on_gpu = false;
    constexpr size_t kMaxGpuPenUnique = gpu_pen_unique_cap<Qwen4Engine>();
    if (has_rep_pen && !recent_tokens.empty()) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        base_pen_ids.reserve(sorted_rec.size() + kMaxDraftRows);
        base_pen_counts.reserve(sorted_rec.size() + kMaxDraftRows);
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            base_pen_ids.push_back(tok);
            base_pen_counts.push_back(cnt);
            i += cnt;
        }
        if (d_pen_ids_ && d_pen_counts_ && base_pen_ids.size() <= kMaxGpuPenUnique && !base_pen_ids.empty()) {
            if (!cuda_copy_h2d_async(d_pen_ids_, base_pen_ids.data(), base_pen_ids.size() * sizeof(int32_t), stream_, err))
                return false;
            if (!cuda_copy_h2d_async(d_pen_counts_, base_pen_counts.data(), base_pen_counts.size() * sizeof(uint32_t), stream_, err))
                return false;
            base_pen_on_gpu = true;
        }
    }

    g_round_trace.xm(4);
    if (!ngram_hit) {
        // Parallel DFlash2 draft (produces B-1 = 7 draft proposals + calibrated token probabilities + pos-0 runner-up).
        // When temperature > 0, uses exact GPU stochastic draft sampling q(·; T, top_p, top_k, rep_penalty)
        // for lossless Leviathan-Chen / Block Verification rejection sampling!
        bool use_stoch = (params.temperature > 0.0f);
        static ::extensa::EnvOnce kEnv_stoch_draft{"EXTENSA_STOCH_DRAFT"};
        if (const char* env_s = kEnv_stoch_draft.get()) {
            use_stoch = (std::atoi(env_s) != 0) && (params.temperature > 0.0f);
        }
        // Dual-Stratum Counterfactual Draft Shaping EMA (EXTENSA_DUAL_SHAPING_EMA=1 default):
        // Re-enables 7-warp parallel counterfactual overlap EMA ({0.45..1.05}) alongside DRAFT_SHAPING=1,
        // keeping params.top_p on high-entropy p=0 (H >= 1.2) and 0.90 on low-entropy / p>=1, while
        // seeding sensible initial betas (p=0 low-H=0.60, p=0 high-H=0.85, p>=1=0.60).
        // Explicit EXTENSA_DRAFT_T_MULT / EXTENSA_DRAFT_SCALE overrides still win.
        const bool shaping_on = use_stoch && draft_shaping_enabled();
        const bool dual_ema_on = use_stoch && dual_shaping_ema_enabled() && stoch_ema_enabled();
        float fixed_mult = 0.0f;
        bool fixed_mult_explicit = false;
        static ::extensa::EnvOnce kEnv_draft_t_mult{"EXTENSA_DRAFT_T_MULT"};
        if (const char* env_m = kEnv_draft_t_mult.get()) {
            if (env_m[0] != '\0') {
                fixed_mult = static_cast<float>(std::atof(env_m));
                fixed_mult_explicit = true;
            }
        }
        static ::extensa::EnvOnce kEnv_draft_scale{"EXTENSA_DRAFT_SCALE"};
        const char* env_sc = kEnv_draft_scale.get();
        const bool draft_scale_explicit = (env_sc != nullptr && env_sc[0] != '\0');
        if (!fixed_mult_explicit && shaping_on) {
            if (draft_scale_explicit || !dual_ema_on) {
                fixed_mult = draft_shaping_scale();
                fixed_mult_explicit = draft_scale_explicit;
            }
        }
        const bool use_dual_shaping = (shaping_on && dual_ema_on && !fixed_mult_explicit);
        const float eff_draft_top_p =
            use_stoch ? (shaping_on ? std::min<float>(params.top_p, draft_shaping_top_p()) : params.top_p) : 1.0f;
        const float eff_top_p_p0_high_h =
            (use_stoch && (use_dual_shaping || df2_p0_kcand40_enabled() || df2_slot_shaping_enabled()))
                ? params.top_p
                : 0.0f;
        // Seed dual-shaping initial betas for any stratum that has not yet received an EMA observation since reset.
        auto stratum_observed = [&](uint32_t s) {
            for (float v : stoch_beta_ema_[s]) {
                if (v > 0.0f) return true;
            }
            return false;
        };
        const float eff_beta_low =
            (use_dual_shaping && !stratum_observed(0u)) ? 0.60f : stoch_beta_low_;
        const float eff_beta_high =
            (use_dual_shaping && !stratum_observed(1u)) ? 0.85f : stoch_beta_high_;
        const float eff_beta_low_p1 =
            (use_dual_shaping && !stratum_observed(2u)) ? 0.60f : stoch_beta_low_p1_;
        const float eff_beta_high_p1 =
            (use_dual_shaping && !stratum_observed(3u)) ? 0.60f : stoch_beta_high_p1_;
        const uint32_t target_top_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                          ? static_cast<uint32_t>(params.top_k)
                                          : 64u;
        const float draft_t = use_stoch ? params.temperature : 0.0f;
        const bool want_stoch_tree = use_stoch && stoch_tree_enabled() && tree_spec_enabled && !constrained_active &&
                                     !has_rep_pen && wait_think_end < 0 && eff_k_cfg <= 64u && max_V >= 3u;
        const bool want_causal_6p2 = use_stoch && !want_stoch_tree && causal_6p2_tree_enabled() && tree_spec_enabled &&
                                     !constrained_active && !has_rep_pen && wait_think_end < 0 && eff_k_cfg <= 64u &&
                                     max_V >= 5u;
        if (use_stoch) {
            const auto& cm = drafter_->cost_model(true);
            stoch_tree_cfg = DraftTreeConfig{};
            stoch_tree_cfg.max_nodes = std::min<uint32_t>({max_V, kMaxLogitsRows, TreeSpecDesc::kMaxNodes});
            stoch_tree_cfg.min_nodes = std::min<uint32_t>(3u, stoch_tree_cfg.max_nodes);
            stoch_tree_cfg.tree_enabled = want_stoch_tree ? 1u : 0u;
            stoch_tree_cfg.causal_6p2_enabled = want_causal_6p2 ? 1u : 0u;
            stoch_tree_cfg.causal_6p2_entropy_thresh = causal_6p2_entropy_thresh();
            stoch_tree_cfg.moe_tail_mask_tau = moe_tail_mask_enabled() ? moe_tail_mask_tau() : 0.0f;
            stoch_tree_cfg.kcand32_enabled = stoch_kcand32_enabled() ? 1u : 0u;
            stoch_tree_cfg.draft_overhead_ms = cm.draft_overhead_ms;
            stoch_tree_cfg.verify_fixed_ms = cm.verify_fixed_ms;
            stoch_tree_cfg.verify_var_unit_ms = cm.verify_var_unit_ms;
            for (uint32_t j = 0u; j < 8u; ++j) stoch_tree_cfg.sigma[j] = cm.sigma[j];
            if ((want_stoch_tree || want_causal_6p2) && stoch_kcand32_enabled() && sam_alt_len > 0u) {
                const uint32_t sl = std::min<uint32_t>(sam_alt_len, 3u);
                stoch_tree_cfg.sam_alt_len = sl;
                for (uint32_t k = 0u; k < sl; ++k) stoch_tree_cfg.sam_alt_ids[k] = sam_alt_ids[k];
            }
            if (ReAnchorState::enabled()) {
                const auto& ra = drafter_->reanchor_state();
                if (ra.bonus_anchor == anchor_tok && ra.stoch_rej_count > 0u && ra.stoch_rej_tok >= 0) {
                    stoch_tree_cfg.reanchor_tok = ra.stoch_rej_tok;
                    stoch_tree_cfg.reanchor_count = std::min<uint32_t>(ra.stoch_rej_count, 8u);
                    for (uint32_t k = 0u; k < stoch_tree_cfg.reanchor_count; ++k) {
                        stoch_tree_cfg.reanchor_top_ids[k] = ra.stoch_rej_ids[k];
                        stoch_tree_cfg.reanchor_top_probs[k] = ra.stoch_rej_probs[k];
                    }
                }
            }
        }
        g_round_trace.xm(5);
        ple_anchor_prefetch_submit(anchor_tok);
        const auto t_d0 = Clock::now();
        g_round_trace.mark(RoundTrace::hD0);
        static ::extensa::EnvOnce kEnv_pre_verify_hook{"EXTENSA_PRE_VERIFY_HOOK"};
        {
            const char* hv = kEnv_pre_verify_hook.get();
            const bool hook_on = !(hv != nullptr && hv[0] == '0' && hv[1] == '\0');
            drafter_->set_wait_hook(hook_on ? [](void* c) { static_cast<Qwen4Engine*>(c)->pre_verify_during_draft(); }
                                            : nullptr,
                                    this);
        }
        struct ClearWaitHook {
            DFlash2Drafter* d;
            ~ClearWaitHook() { d->set_wait_hook(nullptr, nullptr); }
        } clear_wait_hook{drafter_};
        if (!drafter_->draft(anchor_tok, pos_, *w_, d_logits_, stream_, draft_ids, err, draft_probs,
                             use_stoch ? draft_dists : nullptr,
                             draft_t,
                             eff_draft_top_p,
                             params.seed,
                             target_top_k,
                             has_rep_pen ? params.repetition_penalty : 1.0f,
                             base_pen_on_gpu ? d_pen_ids_ : nullptr,
                             base_pen_on_gpu ? d_pen_counts_ : nullptr,
                             base_pen_on_gpu ? static_cast<uint32_t>(base_pen_ids.size()) : 0u,
                             eff_beta_low,
                             eff_beta_high,
                             fixed_mult,
                             &gpu_stoch_used,
                             &pos0_alt_tok,
                             &pos0_alt_prob,
                             eff_beta_low_p1,
                             eff_beta_high_p1,
                             use_stoch ? &stoch_tree_cfg : nullptr,
                             use_stoch ? &stoch_tree : nullptr,
                             draft_conf,
                             draft_conf_exp,
                             eff_top_p_p0_high_h)) {
            return false;
        }
        has_stochastic_draft = use_stoch;
        round_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        g_round_trace.mark(RoundTrace::hD1);
        g_round_trace.gpu(RoundTrace::kD1, stream_);
        stats_.prof_dflash_draft_ms += round_draft_ms;

        // Causal Confidence Verify Trimming (EXTENSA_CAUSAL_TRIM=0 default on 8 GB MOE_STREAM8=1):
        // With EXTENSA_CAUSAL_ALPHA_FIX=1 (default) and EXTENSA_CAUSAL_TRIM=0, pin V = max_V (<= 8) on
        // stochastic DFlash2 rounds unless EXTENSA_SPEC_COST_MODEL or EXTENSA_SPEC_CONF is explicitly set,
        // preventing silent window collapse on creative prose (DEAD_ENDS.md #7) and ensuring 0% TVD bias.
        static ::extensa::EnvOnce kEnv_spec_cost_model{"EXTENSA_SPEC_COST_MODEL"};
        const char* env_cm = kEnv_spec_cost_model.get();
        const bool explicit_cost_model_on = (env_cm != nullptr && env_cm[0] != '\0' && std::atoi(env_cm) != 0);
        if (SpecTrace::get().on()) {
            const auto& cm_t = drafter_->cost_model(has_stochastic_draft);
            for (uint32_t j = 0u; j < kSpecTraceSlots && j + 1u < max_V; ++j) {
                trace_calq[j] = cm_t.calibrated_slot_prob(j, draft_probs[j]);
            }
            trace_cm[0] = cm_t.draft_overhead_ms;
            trace_cm[1] = cm_t.verify_fixed_ms;
            trace_cm[2] = cm_t.verify_var_unit_ms;
            const uint32_t nt = std::min<uint32_t>(kSpecTraceSlots, max_V > 0u ? max_V - 1u : 0u);
            for (uint32_t j = 0u; j < kSpecTraceSlots; ++j) {
                trace_x.tok[j] = (j < nt) ? draft_ids[j] : -1;
                trace_x.top1[j] = -1.0f;
                trace_x.ent[j] = -1.0f;
                if (has_stochastic_draft && j < nt && draft_dists[j].count > 0u) {
                    float mx = 0.0f;
                    for (uint32_t i = 0u; i < draft_dists[j].count && i < DraftPosDist::kMaxK; ++i) {
                        mx = std::max(mx, draft_dists[j].probs[i]);
                    }
                    trace_x.top1[j] = mx;
                    trace_x.ent[j] = draft_dists[j].entropy;
                }
            }
            sam_match_lengths(anchor_tok, draft_ids, nt, trace_x.ml_anchor, trace_x.ml);
        }
        // EXTENSA_SPEC_ISO (opt-in): isotonic acceptance tables fitted on traced rounds + the cost model's step
        // time. Sampled rounds use a causal stopping rule (never reads slot k's drawn token to decide slot k).
        SpecIsoMode iso_mode = SpecIsoMode::kGreedy;
        const bool use_spec_iso = !spec_conf_override_ && !causal_trim_enabled() && SpecCostModel::enabled() &&
                                  spec_iso_mode_for(has_stochastic_draft, params.temperature, spec_iso_mode_mask(),
                                                    iso_mode);
        if (use_spec_iso) {
            static const uint32_t iso_min_v = [] {
                static ::extensa::EnvOnce kEnv_spec_iso_minv{"EXTENSA_SPEC_ISO_MINV"};
                const char* e = kEnv_spec_iso_minv.get();
                return (e != nullptr && e[0] != '\0') ? static_cast<uint32_t>(std::clamp(std::atoi(e), 2, 8)) : 2u;
            }();
            const bool greedy_iso = (iso_mode == SpecIsoMode::kGreedy);
            if (greedy_iso && spec_acc_for_request(params.seed) && max_V >= 3u && max_V - 1u <= kSpecTraceSlots) {
                // EXTENSA_SPEC_ACC (default on, greedy; =0 off): logistic per-slot acceptance predictor (spec_iso.hpp).
                uint32_t acc_ml_anchor = 0u;
                uint32_t acc_ml[kSpecTraceSlots]{};
                sam_match_lengths(anchor_tok, draft_ids, max_V - 1u, acc_ml_anchor, acc_ml);
                V = spec_acc_choose_window(drafter_->cost_model(false), draft_probs, draft_conf, draft_conf_exp,
                                           acc_ml_anchor, acc_ml, max_V, iso_min_v);
            } else {
                V = spec_iso_choose_window(drafter_->cost_model(has_stochastic_draft), iso_mode,
                                           greedy_iso ? draft_probs : draft_conf_exp,
                                           greedy_iso ? draft_probs : draft_conf, max_V, iso_min_v);
            }
        } else if (causal_trim_enabled() && !spec_conf_override_) {
            V = compute_causal_trim_window(draft_conf, draft_conf_exp, max_V, params.temperature <= 0.0f);
        } else if (causal_alpha_fix_enabled() && has_stochastic_draft && !spec_conf_override_ &&
                   !explicit_cost_model_on && max_V <= 8u) {
            V = max_V;
        } else if (has_stochastic_draft && SpecCostModel::enabled() && SpecCostModel::defx_enabled() &&
                   !spec_conf_override_) {
            // EXTENSA_SPEC_DEFX (sampled rounds): the default calibration made causal (slot k priced from its
            // conf_exp, never its drawn token), linear step time, min window 2. Exact under block verification.
            V = drafter_->cost_model(true).choose_verify_window_defx(draft_probs, draft_conf_exp, max_V);
        } else if (SpecCostModel::enabled() && !spec_conf_override_) {
            const uint32_t min_v = (has_stochastic_draft && draft_probs[0] >= 0.35f) ? 4u : 3u;
            V = drafter_->cost_model(has_stochastic_draft).choose_verify_window(
                draft_probs, max_V, min_v, has_stochastic_draft);
        } else if (has_stochastic_draft && !spec_conf_override_) {
            V = compute_stochastic_verify_window(draft_probs, max_V);
        } else {
            V = compute_dynamic_verify_window(draft_probs, max_V, spec_conf_thresh_, /*min_V=*/3u);
        }
        // Wave 2: Strictly causal calibrated low-tau lossless MoE-only tail masking (EXTENSA_MOE_TAIL_MASK=1,
        // tau=0.10): trims dead linear verify tail slots p>=4 (V>=5 always) BEFORE Layer 0 when cumulative
        // causal survival drops below tau (0% TVD, 0.0000 KLD, zero corrupted hidden states!).
        if (moe_tail_mask_enabled() && has_stochastic_draft && !spec_conf_override_ && !causal_trim_enabled() &&
            !constrained_active && !stoch_tree.has_branch() && V > 5u) {
            const auto& cm_tail = drafter_->cost_model(true);
            float causal_surv_p[kMaxVerifyWindow]{};
            for (uint32_t j = 0u; j + 1u < V && j < kMaxVerifyWindow; ++j) {
                causal_surv_p[j] = cm_tail.calibrated_slot_prob(j, draft_probs[j]);
            }
            V = compute_moe_tail_mask_window(causal_surv_p, V, moe_tail_mask_tau(), /*min_tail_p=*/4u);
        }
        trace_v_rule = V;
        if (g_round_trace.get() != nullptr) {
            const auto& cmc = drafter_->cost_model(has_stochastic_draft);
            diag_lin_t2 = cmc.step_ms_linear(2u);
            diag_lin_t8 = cmc.step_ms_linear(8u);
        }
        if (const SpecWCycle& cyc = spec_w_cycle(); cyc.n > 0u && !constrained_active) {
            if (stats_.spec_rounds >= cyc.start) {
                V = std::min<uint32_t>(max_V, cyc.w[(stats_.spec_rounds - cyc.start) % cyc.n]);
                w_cycle_round = true;
                w_cycle_kind = 1;
            } else if (stats_.spec_rounds >= cyc.full_start) {
                V = max_V;
                w_cycle_round = true;
                w_cycle_kind = 2;
            }
        }
        g_round_trace.xm(9);
        // EXTENSA_SPEC_TRACE_FULLV=1 (trace collection only): verify the whole block so every slot gets a label.
        if (SpecTrace::get().full_v() && !constrained_active && !w_cycle_round) V = max_V;
        // When JSON grammar is active on free-value spans, pre-prune invalid DFlash2 drafts AND fuse
        // any deterministic schema-forced suffix (e.g. `,"next_key":`) onto the tail of the SAME window!
        if (grammar_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = grammar->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!grammar->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (sim_st.is_complete()) break;
            }
            if (!sim_st.is_complete() && valid_n < cap_drafts) {
                const auto tail_forced = grammar->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        } else if (tc_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = tool_choice->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!tool_choice->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (!sim_st.is_constraining()) {
                    valid_n = V - 1u;
                    break;
                }
            }
            if (sim_st.is_constraining() && valid_n < cap_drafts) {
                const auto tail_forced = tool_choice->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        }
    }

    // 2. Budget-Matched Speculative Tree:
    //    - Track C1 (T>0, EXTENSA_STOCH_TREE=1): V<=8 without-replacement Sequoia + SpecTr-GBV tree selected by DP
    //    - Greedy / legacy T>0 (EXTENSA_STOCH_TREE=0): 2-Branch tree [anchor, Branch A (V_A-1), optional Branch B (V_B)]
    const bool is_greedy = (params.temperature <= 0.0f && !has_rep_pen);
    const SpecRelaxedConfig spec_rel = spec_relaxed();
    const bool use_stoch_tree = (has_stochastic_draft && gpu_stoch_used &&
                                 (stoch_tree_cfg.tree_enabled != 0u || stoch_tree_cfg.causal_6p2_enabled != 0u) &&
                                 stoch_tree.n_nodes >= 2u && !ngram_hit && !constrained_active && !has_rep_pen &&
                                 !w_cycle_round);
    TreeSpecDesc active_tree{};
    uint32_t V_A = V;
    int32_t branch_b_ids[kMaxVerifyWindow]{};
    uint32_t V_B = 0u;
    if (use_stoch_tree) {
        active_tree = stoch_tree;
        if (!active_tree.has_branch() && !spec_conf_override_ && V < active_tree.n_nodes) {
            active_tree = TreeSpecDesc::make_linear(V);
        }
        V_A = active_tree.n_nodes;
        V_B = 0u;
    } else if (tree_spec_enabled && !ngram_hit && !has_rep_pen && max_new_tokens >= 2u && !w_cycle_round) {
        const uint32_t max_total_V = std::min<uint32_t>({kMaxLogitsRows, rem_ctx, max_V});
        if (is_greedy && sam_alt_len >= 2u && sam_alt_ids[0] != draft_ids[0] && max_total_V >= 5u) {
            // Hybrid SAM + DFlash2: trim Branch A tail by 1..2 if needed so V_A + V_B <= max_total_V!
            const uint32_t cap_b = std::min<uint32_t>({sam_alt_len, 3u, max_new_tokens - 1u});
            if (V_A + cap_b > max_total_V && V_A > 3u) {
                V_A = std::max<uint32_t>(3u, max_total_V - cap_b);
            }
            if (V_A + cap_b <= max_total_V) {
                for (uint32_t k = 0u; k < cap_b; ++k) branch_b_ids[k] = sam_alt_ids[k];
                V_B = cap_b;
            }
        } else if (pos0_alt_tok >= 0 && pos0_alt_tok != draft_ids[0] &&
                   pos0_alt_tok != S::kEosTokenId && pos0_alt_tok != S::kEotTokenId &&
                   max_total_V >= 4u) {
            if (is_greedy && draft_probs[0] < 0.58f && pos0_alt_prob >= 0.16f) {
                // Trade 1 low-value Branch A tail slot (if V_A >= 4) for a high-value pos-0 runner-up!
                if (V_A >= 4u) --V_A;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
                int32_t mpos = -1;
                uint32_t mlen = 0u;
                if (V_A + 2u <= max_total_V && max_new_tokens >= 3u &&
                    sam_query_suffix_after(anchor_tok, pos0_alt_tok, mpos, mlen) && mpos >= 0 && mlen >= 4u) {
                    const size_t i = static_cast<size_t>(mpos);
                    const size_t n = history_tokens_.size();
                    const uint32_t cap_ext = std::min<uint32_t>({2u, max_total_V - V_A - 1u, max_new_tokens - 2u});
                    for (uint32_t k = 0u; k < cap_ext && i + 1u + k < n; ++k) {
                        const int32_t cand = history_tokens_[i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        branch_b_ids[V_B++] = cand;
                    }
                } else if (ReAnchorState::enabled() && max_new_tokens >= 3u) {
                    // Phase 10B (opt-in): Seed Branch B continuation from rejected-row target argmax (1-tok shift)
                    // or zero-cost Markov selector walk from pos0_alt_tok (budget-matched within max_total_V!).
                    const auto& ra = drafter_->reanchor_state();
                    if (ra.rej_count >= 1u && ra.bonus_anchor == anchor_tok && pos0_alt_tok == ra.rej_tokens[0]) {
                        const uint32_t avail_ra = std::min<uint32_t>({ra.rej_count, 2u, max_new_tokens - 2u});
                        for (uint32_t k = 0u; k < avail_ra; ++k) {
                            const int32_t cand = ra.rej_argmax[k];
                            if (cand < 0 || cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                            if (V_A + V_B >= max_total_V) {
                                if (V_A > 4u) --V_A;
                                else break;
                            }
                            branch_b_ids[V_B++] = cand;
                        }
                    } else {
                        int32_t alt_c[2]{-1, -1};
                        float alt_p[2]{0.0f, 0.0f};
                        const uint32_t n_alt = drafter_->last_pos0_alt_cont(alt_c, alt_p);
                        for (uint32_t k = 0u; k < n_alt && V_B < 3u && V_B + 1u < max_new_tokens; ++k) {
                            const float min_p = (k == 0u) ? 0.35f : 0.45f;
                            if (alt_c[k] < 0 || alt_p[k] < min_p ||
                                alt_c[k] == S::kEosTokenId || alt_c[k] == S::kEotTokenId) {
                                break;
                            }
                            if (V_A + V_B >= max_total_V) {
                                if (V_A > 4u) --V_A;
                                else break;
                            }
                            branch_b_ids[V_B++] = alt_c[k];
                        }
                    }
                }
            } else if (!is_greedy && has_stochastic_draft && gpu_stoch_used && eff_k_cfg <= 64u &&
                       !no_det_branch_b_stoch_enabled() &&
                       draft_probs[0] < 0.72f && pos0_alt_prob >= 0.12f) {
                // Lossless T>0: preserve full Block Verification chain (only cap V_A <= 7 so V <= 8!)
                if (V_A >= max_total_V) V_A = max_total_V - 1u;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
            }
        }
        // Phase 10B (opt-in): Rejected-row insertion re-anchor splice on Branch A tail (0 extra verify cost!).
        // If previous round inserted 1 token `anchor_tok` before our drafted suffix (draft_ids[0] == ra.rej_tokens[0]),
        // splice the target's already-computed argmax `ra.rej_argmax` into low-confidence Branch A tail slots.
        if (ReAnchorState::enabled() && is_greedy && V_B == 0u && V_A >= 3u) {
            const auto& ra = drafter_->reanchor_state();
            if (ra.rej_count >= 1u && ra.bonus_anchor == anchor_tok && draft_ids[0] == ra.rej_tokens[0]) {
                for (uint32_t k = 0u; k < ra.rej_count && k + 1u < V_A - 1u; ++k) {
                    const int32_t cand = ra.rej_argmax[k];
                    if (cand < 0 || cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    if (draft_probs[k + 1u] < 0.45f && cand != draft_ids[k + 1u]) {
                        draft_ids[k + 1u] = cand;
                        break;
                    }
                    if (k + 1u < ra.rej_count && draft_ids[k + 1u] != ra.rej_tokens[k + 1u]) break;
                }
            }
        }
    }
    // If thinking with a pending JSON schema grammar, never verify draft tokens PAST `</think>` in the same round!
    if (wait_think_end >= 0) {
        for (uint32_t k = 0u; k + 1u < V_A; ++k) {
            if (draft_ids[k] == wait_think_end) {
                V_A = k + 1u;
                break;
            }
        }
        for (uint32_t k = 0u; k < V_B; ++k) {
            if (branch_b_ids[k] == wait_think_end) {
                V_B = k;
                break;
            }
        }
    }
    const bool use_greedy_relaxed =
        is_greedy && spec_rel.enabled() && !constrained_active && !has_rep_pen &&
        d_verify_res_ != nullptr && d_verify_draft_ids_ != nullptr && (V_A + V_B <= kMaxLogitsRows);
    // For legacy T>0 2-branch (EXTENSA_STOCH_TREE=0) or opt-in greedy-relaxed 2-branch, express Branch B as a
    // deterministic tree branch so single-kernel GPU verify resolves Branch B + bonus token in ONE launch & ONE D2H!
    if (!use_stoch_tree && (!is_greedy || use_greedy_relaxed) && V_B > 0u && V_A + V_B <= TreeSpecDesc::kMaxNodes) {
        active_tree = TreeSpecDesc::make_two_branch(V_A, V_B);
        for (uint32_t j = 0u; j < V_B; ++j) {
            active_tree.det_mask |= static_cast<uint8_t>(1u << (V_A + j));
        }
    }
    const uint32_t branch_split = (!active_tree.has_branch() && V_B > 0u) ? V_A : 0u;
    const uint32_t n_draft_verify = V_A - 1u;
    V = V_A + V_B;

    int32_t verify_ids[kMaxVerifyWindow]{};
    verify_ids[0] = anchor_tok;
    for (uint32_t i = 0; i < n_draft_verify; ++i) {
        verify_ids[1u + i] = draft_ids[i];
    }
    for (uint32_t i = 0; i < V_B; ++i) {
        verify_ids[V_A + i] = branch_b_ids[i];
    }

    const int32_t base_pos = pos_;
    const int32_t base_prev1 = prev_tok1_;
    const int32_t base_prev2 = prev_tok2_;
    const size_t base_hist_size = history_tokens_.size();

    // 3. Exact V-token target verification pass (linear, 2-branch, or V<=8 Sequoia tree!)
    const uint32_t greedy_rel_k = 20u;
    const uint32_t lmhead_topk_k = use_greedy_relaxed ? greedy_rel_k : eff_k_cfg;
    const bool use_fused_lmhead_argmax = !constrained_active && is_greedy && !use_greedy_relaxed && (V <= kMaxVerifyWindow);
    const bool use_fused_lmhead_topk =
        !constrained_active && !has_rep_pen && (V <= kMaxLogitsRows) &&
        ((!is_greedy && params.temperature > 0.0f && eff_k_cfg <= 64u) || use_greedy_relaxed) &&
        ((ops::lmhead_cluster_enabled() && lmhead_cluster_idx_.valid() && lmhead_cluster_scratch_vram_.base() != nullptr) ||
         (ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head))) &&
        w_->lm_head.bf16_ref == nullptr;
    auto* d_fused_tk_ids = use_fused_lmhead_topk ? reinterpret_cast<int32_t*>(d_b_tmp4096_) : nullptr;
    auto* d_fused_tk_vals = use_fused_lmhead_topk ? (d_b_tmp4096_ + static_cast<size_t>(V) * lmhead_topk_k) : nullptr;
    g_round_trace.xm(10);
    const double cpu_ms_before_verify = stats_.miss_h2d_ms;
    const auto t_v0 = Clock::now();
    g_round_trace.mark(RoundTrace::hV0);
    if (!forward_chunk(verify_ids, V, /*compute_last_logits=*/true, err, /*verify_mode=*/true, is_greedy && !use_greedy_relaxed,
                       use_fused_lmhead_argmax ? d_verify_argmax_ids_ : nullptr,
                       d_fused_tk_ids, d_fused_tk_vals, use_fused_lmhead_topk ? lmhead_topk_k : 0u, branch_split,
                       nullptr, nullptr, 0u, nullptr, active_tree)) {
        return false;
    }
    g_round_trace.mark(RoundTrace::hFc1);

    // SPEC-09 §3.2: Apply repetition penalty directly on GPU when unique recent tokens fit in scratch (<= 16,384)!
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> pen_ids = base_pen_ids;
        std::vector<uint32_t> pen_counts = base_pen_counts;
        const size_t base_unique = pen_ids.size();
        for (uint32_t j = 0; j < n_draft_verify; ++j) {
            const int32_t d = draft_ids[j];
            if (d < 0 || static_cast<uint32_t>(d) >= S::kVocabSize) continue;
            if (std::binary_search(pen_ids.begin(), pen_ids.begin() + static_cast<std::ptrdiff_t>(base_unique), d))
                continue;
            bool dup = false;
            for (size_t k = base_unique; k < pen_ids.size(); ++k) {
                if (pen_ids[k] == d) { dup = true; break; }
            }
            if (!dup) {
                pen_ids.push_back(d);
                pen_counts.push_back(0u);
            }
        }
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                // Phase 13B: Use d_b_tmp8192_ (262K floats = 1 MiB) so up to 65,536 unique tokens fit with 0 extra VRAM!
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp8192_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp8192_ + kMaxGpuPenUnique);
                auto* d_pen_draft = reinterpret_cast<int32_t*>(d_b_tmp512_c_);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (n_draft_verify > 0u) {
                    if (!cuda_copy_h2d_async(d_pen_draft, draft_ids, n_draft_verify * sizeof(int32_t), stream_, err))
                        return false;
                }
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, V, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        n_draft_verify > 0u ? d_pen_draft : nullptr, n_draft_verify, params.repetition_penalty,
                        stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    uint32_t matched_drafts = 0;
    uint32_t win_branch = 0;  // 0 = Branch A / primary linear prefix, 1 = Branch B / non-linear tree branch
    uint32_t win_leaf = 0;
    uint64_t win_path_packed = 0ull;
    bool use_gpu_accept_ran = false;
    int32_t bonus_tok = -1;

    if (grammar_active) {
        // Grammar-Guided Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_grammar_row = [&](uint32_t r, const server::JsonSchemaGrammar::State& st, int32_t& out_tok) -> bool {
            if (st.is_complete()) {
                out_tok = S::kEosTokenId;
                return true;
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (grammar->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = grammar->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = grammar->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                // 100% deterministic schema-forced token (head or fused tail): accept directly!
                if (!grammar->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                grammar->add_forced_tokens_emitted(1u);
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_grammar_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!grammar->advance_state(st, t_tok)) break;
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_grammar_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (tc_active) {
        // Tool-Choice Forced / NameSpan Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_tc_row = [&](uint32_t r, const server::ToolChoiceRunner::State& st, int32_t& out_tok) -> bool {
            if (st.phase == server::ToolChoiceRunner::Phase::Prefix) {
                const auto f1 = tool_choice->forced_draft_tokens_from(st, 1u);
                if (!f1.empty()) {
                    out_tok = f1[0];
                    ++stats_.grammar_forced_tokens;
                    tool_choice->add_forced_tokens_emitted(1u);
                    return true;
                }
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (tool_choice->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = tool_choice->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                if (out_tok < 0) out_tok = S::kEosTokenId;
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = tool_choice->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                if (!tool_choice->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                tool_choice->add_forced_tokens_emitted(1u);
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_tc_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!tool_choice->advance_state(st, t_tok)) break;
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_tc_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (use_greedy_relaxed) {
        // Opt-in FLy entropy-gated relaxed greedy verification (EXTENSA_SPEC_RELAXED / --spec-relaxed).
        use_gpu_accept_ran = true;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * greedy_rel_k;
        if (!use_fused_lmhead_topk) {
            if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, greedy_rel_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
        }
        const uint32_t n_upload_drafts = (V > 1u) ? (V - 1u) : 0u;
        if (n_upload_drafts > 0u) {
            std::memcpy(h_verify_draft_ids_, verify_ids + 1u, n_upload_drafts * sizeof(int32_t));
            if (!small_h2d(d_verify_draft_ids_, h_verify_draft_ids_, n_upload_drafts * sizeof(int32_t))) {
                return false;
            }
        }
        if (!kernels::verify_accept_stochastic_batch_ex(
                d_tk_ids, d_tk_vals, V, greedy_rel_k, d_verify_draft_ids_, nullptr,
                /*has_stoch_draft=*/false, /*use_block_verify=*/false,
                /*temperature=*/1.0f, /*top_p=*/1.0f, params.seed, base_pos,
                S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err, active_tree,
                spec_rel.tau, spec_rel.min_entropy, /*greedy_relaxed=*/true)) {
            return false;
        }
        if (!small_d2h(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult))) {
            return false;
        }
        if (!cuda_stream_sync(stream_, err)) return false;

        matched_drafts = h_verify_res_->matched_drafts;
        bonus_tok = h_verify_res_->bonus_tok;
        win_branch = h_verify_res_->win_branch;
        win_leaf = h_verify_res_->win_leaf;
        win_path_packed = h_verify_res_->win_path_packed;
    } else if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!use_fused_lmhead_argmax) {
            if (!kernels::argmax_batch_f32(d_logits_, V, S::kVocabSize, d_b_tmp8192_, d_verify_argmax_ids_, stream_, err)) {
                return false;
            }
        }
        if (!small_d2h(h_verify_argmax_ids_, d_verify_argmax_ids_, V * sizeof(int32_t))) return false;
        g_round_trace.gpu(RoundTrace::kAcc, stream_);
        if (!cuda_stream_sync(stream_, err)) return false;

        if (h_verify_argmax_ids_[0] == draft_ids[0]) {
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                if (h_verify_argmax_ids_[r] == draft_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[r];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[n_draft_verify];
        } else if (V_B > 0u && h_verify_argmax_ids_[0] == branch_b_ids[0]) {
            win_branch = 1u;
            matched_drafts = 1u;
            for (uint32_t r = 1u; r < V_B; ++r) {
                if (h_verify_argmax_ids_[V_A + r - 1u] == branch_b_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[V_A + r - 1u];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[V_A + V_B - 1u];
        } else {
            bonus_tok = h_verify_argmax_ids_[0];
        }
    } else {
        const uint32_t eff_k = eff_k_cfg;
        const bool use_gpu_topk = (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && eff_k <= 64u);
        const bool use_gpu_accept = use_gpu_topk && d_verify_res_ && d_verify_draft_ids_ &&
                                    (!has_stochastic_draft || gpu_stoch_used);

        if (use_gpu_accept) {
            use_gpu_accept_ran = true;
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
            if (!use_fused_lmhead_topk) {
                if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                             stream_, err)) {
                    return false;
                }
            }
            const uint32_t n_upload_drafts = (V > 1u) ? (V - 1u) : 0u;
            if (n_upload_drafts > 0u) {
                std::memcpy(h_verify_draft_ids_, verify_ids + 1u, n_upload_drafts * sizeof(int32_t));
                if (!small_h2d(d_verify_draft_ids_, h_verify_draft_ids_, n_upload_drafts * sizeof(int32_t))) {
                    return false;
                }
            }
            bool use_block_verify = true;
            static ::extensa::EnvOnce kEnv_block_verify{"EXTENSA_BLOCK_VERIFY"};
            if (const char* env_bv = kEnv_block_verify.get()) {
                use_block_verify = (std::atoi(env_bv) != 0);
            }
            // Track C1+C2: Exact lossless Block Verification (linear) OR Sequoia + SpecTr-GBV Traversal Verification
            // (V<=8 tree / legacy Branch B) in ONE single kernel launch & ONE 256-byte D2H!
            // (When opt-in --spec-relaxed / EXTENSA_SPEC_RELAXED is enabled, applies FLy entropy-gated relaxation.)
            if (!kernels::verify_accept_stochastic_batch_ex(
                    d_tk_ids, d_tk_vals, V, eff_k, d_verify_draft_ids_,
                    (has_stochastic_draft && gpu_stoch_used) ? drafter_->draft_dists_dev() : nullptr,
                    has_stochastic_draft, use_block_verify,
                    params.temperature, params.top_p, params.seed, base_pos,
                    S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err, active_tree,
                    spec_rel.tau, spec_rel.min_entropy, /*greedy_relaxed=*/false)) {
                return false;
            }
            // Wave 2: Zero-VRAM 32 KB OnlineSPEC prompt-local logit-residual EMA update (< 3 us, overlapped before sync!).
            if (online_spec_bias_enabled() && online_spec_alpha() > 0.0f && has_stochastic_draft && gpu_stoch_used &&
                !ngram_hit && !constrained_active && drafter_ != nullptr && drafter_->online_bias_dev() != nullptr) {
                if (!dflash2_kernels::online_spec_update(
                        drafter_->online_bias_dev(), d_tk_ids, d_tk_vals, V, eff_k,
                        drafter_->draft_dists_dev(), /*max_rows_to_update=*/2u,
                        params.temperature, params.top_p, online_spec_alpha(), kOnlineSpecEta,
                        stream_, err, active_tree)) {
                    return false;
                }
            }
            if (!small_d2h(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult))) {
                return false;
            }
            g_round_trace.gpu(RoundTrace::kAcc, stream_);
            if (!cuda_stream_sync(stream_, err)) return false;

            matched_drafts = h_verify_res_->matched_drafts;
            bonus_tok = h_verify_res_->bonus_tok;
            win_branch = h_verify_res_->win_branch;
            win_leaf = h_verify_res_->win_leaf;
            win_path_packed = h_verify_res_->win_path_packed;

            // Track B1 + Shatterhorizon: Dual-stratum 7-warp parallel counterfactual online calibration.
            // Enabled alongside DRAFT_SHAPING=1 when EXTENSA_DUAL_SHAPING_EMA=1 (default) over widened {0.45..1.05};
            // falls back to legacy (!DRAFT_SHAPING) over {0.55..1.15} when EXTENSA_DUAL_SHAPING_EMA=0.
            const bool dual_ema_active = dual_shaping_ema_enabled();
            if ((!draft_shaping_enabled() || dual_ema_active) && stoch_ema_enabled() && h_verify_res_->has_ov_grid) {
                const float* beta_grid = dual_ema_active ? kDualShapingBetaGrid : kStochBetaGrid;
                const uint32_t s0 = (h_verify_res_->pos0_entropy < 1.2f) ? 0u : 1u;
                auto& ema0 = stoch_beta_ema_[s0];
                float best_v0 = -1.0f;
                uint32_t best_m0 = dual_ema_active ? ((s0 == 0u) ? 2u : 4u) : ((s0 == 0u) ? 2u : 3u);
                for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                    const float ov = h_verify_res_->ov_grid[m];
                    ema0[m] = (ema0[m] <= 0.0f) ? ov : (0.92f * ema0[m] + 0.08f * ov);
                    if (ema0[m] > best_v0) {
                        best_v0 = ema0[m];
                        best_m0 = m;
                    }
                }
                if (s0 == 0u) stoch_beta_low_ = beta_grid[best_m0];
                else stoch_beta_high_ = beta_grid[best_m0];

                if (h_verify_res_->has_ov_grid_p1) {
                    const uint32_t s1 = (h_verify_res_->pos1_entropy < 1.2f) ? 2u : 3u;
                    auto& ema1 = stoch_beta_ema_[s1];
                    float best_v1 = -1.0f;
                    uint32_t best_m1 = dual_ema_active ? 2u : ((s1 == 2u) ? 2u : 3u);
                    for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                        const float ov = h_verify_res_->ov_grid_p1[m];
                        ema1[m] = (ema1[m] <= 0.0f) ? ov : (0.92f * ema1[m] + 0.08f * ov);
                        if (ema1[m] > best_v1) {
                            best_v1 = ema1[m];
                            best_m1 = m;
                        }
                    }
                    if (s1 == 2u) stoch_beta_low_p1_ = beta_grid[best_m1];
                    else stoch_beta_high_p1_ = beta_grid[best_m1];
                }
            }
        } else {
            // Host fallback (CPU selector, top_k > 64, or >16K unique recent tokens)
            std::vector<int32_t> gpu_top_ids;
            std::vector<float> gpu_top_vals;
            std::vector<float> all_logits;
            if (use_gpu_topk) {
                auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
                auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
                if (!use_fused_lmhead_topk) {
                    if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                                 stream_, err)) {
                        return false;
                    }
                }
                gpu_top_ids.resize(static_cast<size_t>(V) * eff_k);
                gpu_top_vals.resize(static_cast<size_t>(V) * eff_k);
                if (!cuda_copy_d2h_async(gpu_top_ids.data(), d_tk_ids, gpu_top_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_d2h_async(gpu_top_vals.data(), d_tk_vals, gpu_top_vals.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            } else {
                all_logits.resize(static_cast<size_t>(V) * S::kVocabSize);
                if (!cuda_copy_d2h_async(all_logits.data(), d_logits_, all_logits.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            }

            std::vector<int32_t> cur_recent;
            if (has_rep_pen && !gpu_rep_pen_applied) cur_recent = recent_tokens;
            auto build_dist = [&](uint32_t r, std::vector<std::pair<float, int32_t>>& dist_out) {
                if (use_gpu_topk) {
                    dist_out.resize(eff_k);
                    const size_t base = static_cast<size_t>(r) * eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        dist_out[i] = {gpu_top_vals[base + i], gpu_top_ids[base + i]};
                    }
                } else {
                    float* lr = all_logits.data() + static_cast<size_t>(r) * S::kVocabSize;
                    if (has_rep_pen && !gpu_rep_pen_applied) {
                        const float rp = params.repetition_penalty;
                        for (int32_t t : cur_recent) {
                            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                                lr[t] = (lr[t] > 0.0f) ? (lr[t] / rp) : (lr[t] * rp);
                            }
                        }
                    }
                    if (params.temperature <= 0.0f) {
                        const int32_t best = static_cast<int32_t>(std::max_element(lr, lr + S::kVocabSize) - lr);
                        dist_out = {{1.0f, best}};
                        return;
                    }
                    dist_out.clear();
                    dist_out.reserve(S::kVocabSize);
                    for (uint32_t i = 0; i < S::kVocabSize; ++i) dist_out.emplace_back(lr[i], static_cast<int32_t>(i));
                    std::nth_element(dist_out.begin(), dist_out.begin() + eff_k, dist_out.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    dist_out.resize(eff_k);
                    std::sort(dist_out.begin(), dist_out.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                const float inv_t = 1.0f / params.temperature;
                const float ml = dist_out[0].first;
                float sum = 0.0f;
                for (auto& pr : dist_out) {
                    pr.first = std::exp((pr.first - ml) * inv_t);
                    sum += pr.first;
                }
                for (auto& pr : dist_out) pr.first /= sum;
                if (params.top_p < 1.0f) {
                    float cum = 0.0f;
                    uint32_t cut = eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        cum += dist_out[i].first;
                        if (cum >= params.top_p) { cut = i + 1u; break; }
                    }
                    dist_out.resize(cut);
                    float nsum = 0.0f;
                    for (const auto& pr : dist_out) nsum += pr.first;
                    for (auto& pr : dist_out) pr.first /= nsum;
                }
            };

            auto lookup_q = [&](uint32_t r, int32_t tok_id) -> float {
                if (!has_stochastic_draft) return (tok_id == draft_ids[r]) ? 1.0f : 0.0f;
                const auto& qd = draft_dists[r];
                float q_sum = 0.0f;
                for (uint32_t i = 0; i < qd.count; ++i) {
                    if (qd.ids[i] == tok_id) q_sum += qd.probs[i];
                }
                return q_sum;
            };
            std::vector<std::pair<float, int32_t>> dist;
            std::vector<std::pair<float, int32_t>> dist_row0;
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                build_dist(r, dist);
                if (r == 0u) dist_row0 = dist;
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                float pd = 0.0f;
                for (const auto& pr : dist) {
                    if (pr.second == d) { pd = pr.first; break; }
                }
                const float qd = lookup_q(r, d);
                float accept_scale = 1.0f;
                if (spec_rel.enabled() && pd > 0.0f) {
                    float H = 0.0f;
                    for (const auto& pr : dist) {
                        if (pr.first > 1e-12f) H -= pr.first * std::log(pr.first);
                    }
                    if (H >= spec_rel.min_entropy) {
                        accept_scale = std::exp(spec_rel.tau);
                    }
                }
                const float accept_prob = (qd > 0.0f) ? std::min(1.0f, (pd * accept_scale) / qd)
                                                      : std::min(1.0f, pd * accept_scale);
                if (ops::philox_u01(params.seed, sample_pos, ops::kPhiloxAccept) < accept_prob) {
                    ++matched_drafts;
                    if (has_rep_pen && !gpu_rep_pen_applied) cur_recent.push_back(d);
                } else {
                    float rem = 0.0f;
                    for (const auto& pr : dist) {
                        const float qx = lookup_q(r, pr.second);
                        const float diff = pr.first - qx;
                        if (diff > 0.0f) rem += diff;
                    }
                    if (rem <= 0.0f) {
                        bonus_tok = d;
                    } else {
                        float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxCorrect) * rem;
                        bonus_tok = d;
                        for (const auto& pr : dist) {
                            const float qx = lookup_q(r, pr.second);
                            const float diff = pr.first - qx;
                            if (diff <= 0.0f) continue;
                            bonus_tok = pr.second;
                            draw -= diff;
                            if (draw <= 0.0f) break;
                        }
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                build_dist(n_draft_verify, dist);
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft_verify));
                float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxBonus);
                bonus_tok = dist.back().second;
                for (const auto& pr : dist) {
                    draw -= pr.first;
                    if (draw <= 0.0f) { bonus_tok = pr.second; break; }
                }
            }
            // Host fallback OnlineSPEC update (32 KB table) when CPU selector is active
            if (online_spec_bias_enabled() && online_spec_alpha() > 0.0f && has_stochastic_draft &&
                !ngram_hit && !constrained_active && !dist_row0.empty() && drafter_ != nullptr &&
                drafter_->online_bias_host() != nullptr && draft_dists[0].raw_count > 0u) {
                OnlineSpecEntry* tbl = drafter_->online_bias_host();
                const float alpha_os = online_spec_alpha();
                const DraftPosDist& qd0 = draft_dists[0];
                const uint32_t rk = std::min<uint32_t>(qd0.raw_count, DraftPosDist::kMaxK);
                const float inv_t = 1.0f / std::max(params.temperature, 1e-4f);
                float q_raw[DraftPosDist::kMaxK]{};
                float ml_q = -1e30f;
                for (uint32_t j = 0u; j < rk; ++j) {
                    const float prev_b = alpha_os * online_spec_lookup(tbl, qd0.raw_ids[j]);
                    q_raw[j] = qd0.raw_scores[j] - prev_b;
                    ml_q = std::max(ml_q, q_raw[j]);
                }
                float sum_q = 0.0f;
                for (uint32_t j = 0u; j < rk; ++j) {
                    q_raw[j] = std::exp((q_raw[j] - ml_q) * inv_t);
                    sum_q += q_raw[j];
                }
                if (sum_q > 0.0f) {
                    for (uint32_t j = 0u; j < rk; ++j) q_raw[j] /= sum_q;
                }
                for (const auto& pr : dist_row0) {
                    if (pr.second < 0 || pr.first <= 1e-6f) continue;
                    float qt = 1e-4f;
                    for (uint32_t j = 0u; j < rk; ++j) {
                        if (qd0.raw_ids[j] == pr.second) {
                            qt = std::max(q_raw[j], 1e-4f);
                            break;
                        }
                    }
                    const float resid = std::log(std::max(pr.first, 1e-6f)) - std::log(qt);
                    online_spec_update_entry(tbl, pr.second, resid, kOnlineSpecEta);
                }
            }
        }
    }
    const double round_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
    g_round_trace.mark(RoundTrace::hV1);
    finish_cpu_async();
    const double round_cpu_ms = std::max(0.0, stats_.miss_h2d_ms - cpu_ms_before_verify);
    stats_.prof_dflash_verify_ms += round_verify_ms;

    // Phase 10B + Track C2 (opt-in): Record rejected verify rows for greedy argmax OR stochastic lossless mixture ReAnchor!
    if (drafter_) {
        auto& ra = drafter_->reanchor_state();
        ra.clear();
        if (ReAnchorState::enabled() && is_greedy && !use_greedy_relaxed && !constrained_active && win_branch == 0u &&
            matched_drafts < n_draft_verify && bonus_tok >= 0 &&
            bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId) {
            const uint32_t rej_start = matched_drafts + 1u;  // verify_ids index of first rejected draft token
            const uint32_t avail = (V_A > rej_start) ? std::min<uint32_t>(V_A - rej_start, ReAnchorState::kMaxRej) : 0u;
            ra.bonus_anchor = bonus_tok;
            for (uint32_t k = 0u; k < avail; ++k) {
                ra.rej_tokens[k] = verify_ids[rej_start + k];
                ra.rej_argmax[k] = h_verify_argmax_ids_[rej_start + k];
            }
            ra.rej_count = avail;
        } else if (ReAnchorState::enabled() && !is_greedy && !constrained_active && use_gpu_accept_ran &&
                   h_verify_res_ != nullptr && h_verify_res_->rej_count > 0u && h_verify_res_->rej_tok >= 0 &&
                   bonus_tok >= 0 && bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId) {
            ra.bonus_anchor = bonus_tok;
            ra.stoch_rej_tok = h_verify_res_->rej_tok;
            ra.stoch_rej_count = std::min<uint32_t>(h_verify_res_->rej_count, 8u);
            for (uint32_t k = 0u; k < ra.stoch_rej_count; ++k) {
                ra.stoch_rej_ids[k] = h_verify_res_->rej_top_ids[k];
                ra.stoch_rej_probs[k] = h_verify_res_->rej_top_probs[k];
            }
        }
    }

    g_round_trace.xm(20);
    // 4. Stop cleanly if any accepted draft token is EOS/EOT (or `</tool_call>` when disable_parallel is active)
    const bool use_gpu_tree_tokens = (use_gpu_accept_ran && active_tree.has_branch() && h_verify_res_ != nullptr);
    const int32_t* win_drafts = use_gpu_tree_tokens
                                    ? h_verify_res_->win_tokens
                                    : ((win_branch == 1u) ? branch_b_ids : draft_ids);
    const int32_t stop_tool_close_id =
        (tool_choice != nullptr && tool_choice->is_active() && tool_choice->disable_parallel())
            ? tool_choice->tool_call_close_id()
            : -1;
    if (matched_drafts >= max_new_tokens) {
        matched_drafts = max_new_tokens - 1u;
    }
    uint32_t accepted = matched_drafts + 1u;
    bool stopped_on_draft_eos = false;
    for (uint32_t i = 0; i < matched_drafts; ++i) {
        const int32_t dt = win_drafts[i];
        out_tokens.push_back(dt);
        if (dt == S::kEosTokenId || dt == S::kEotTokenId ||
            (stop_tool_close_id >= 0 && dt == stop_tool_close_id)) {
            accepted = i + 1u;
            stopped_on_draft_eos = true;
            break;
        }
    }
    if (!stopped_on_draft_eos) {
        out_tokens.push_back(bonus_tok);
    }
    if (active_tree.has_branch()) {
        const uint32_t commit_depth = (accepted > 0u) ? (accepted - 1u) : 0u;
        win_leaf = (commit_depth <= active_tree.depth[win_leaf]) ? active_tree.anc(win_leaf, commit_depth) : win_leaf;
        win_path_packed = active_tree.pack_path_to(win_leaf);
    }

    // 5. ReplaySSM + Stage 4 R4 immutable commits on dedicated commit_stream_ (linear, 2-branch, or V<=8 tree!),
    //    fully overlapped behind drafter_->defer_commit(...) + next-round drafter_->draft(...) on stream_!
    const uint32_t branch_b_commit = (!active_tree.has_branch() && win_branch == 1u && accepted > 1u) ? V_A : 0u;
    // CRITICAL STOCH_TREE FIX: gdn_commit_all_layers[_f16]_inline unpacks path_packed as 4-bit nibbles
    // ((path_packed >> (t*4)) & 0xF), whereas TreeSpecDesc::pack_path_to packs 8-bit bytes for all other kernels!
    const uint64_t inline_gdn_path =
        (win_path_packed != 0ull) ? TreeSpecDesc::pack_path_nibbles(win_path_packed, accepted) : 0ull;
    double round_rollback_ms = 0.0;
    {
        const auto t_r0 = Clock::now();
        const bool cg_on = (blas_.is_sm61() && !profile_ && !lg_failed_ && !lg_capturing_ && lg_warm_calls_ >= 2u &&
                            !has_nvme_spilled_kv() && !g_la_trace.on() &&
                            (lg_override_ >= 0 ? lg_override_ == 1 : layer_graph_enabled()) &&
                            (cg_override_ >= 0 ? cg_override_ == 1 : commit_graph_enabled()));
        auto launch_deferred_commit = [&]() -> bool {
            if (!cuda_event_record(ev_commit_fork_, stream_, err)) return false;
            if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return false;
            if (cg_on && !layer_graph_begin(kLgSlotCommit, err, commit_stream_)) return false;
            if (gdn_state_fp16_) {
                if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
                    if (!kernels::gdn_commit_all_layers_f16_inline(
                            reinterpret_cast<uint16_t*>(d_state_base_),
                            gdn_state_layer_stride_elems_,
                            d_verify_gdn_conv_in_, d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_,
                            d_gdn_conv_w_ptrs_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                            S::kGdnQkvDim, S::kGdnKeyDim,
                            S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps,
                            commit_stream_, err, branch_b_commit, inline_gdn_path)) {
                        return false;
                    }
                } else {
                    if (!kernels::gdn_commit_all_layers_f16(reinterpret_cast<uint16_t*>(d_state_base_),
                                                            gdn_state_layer_stride_elems_,
                                                            d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                            S::kGdnQkvDim, S::kGdnKeyDim,
                                                            S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err,
                                                            branch_b_commit, win_path_packed)) {
                        return false;
                    }
                }
            } else {
                if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
                    if (!kernels::gdn_commit_all_layers_inline(
                            reinterpret_cast<float*>(d_state_base_),
                            gdn_state_layer_stride_elems_,
                            d_verify_gdn_conv_in_, d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_,
                            d_gdn_conv_w_ptrs_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                            S::kGdnQkvDim, S::kGdnKeyDim,
                            S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps,
                            commit_stream_, err, branch_b_commit, inline_gdn_path)) {
                        return false;
                    }
                } else {
                    if (!kernels::gdn_commit_all_layers(reinterpret_cast<float*>(d_state_base_),
                                                        gdn_state_layer_stride_elems_,
                                                        d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                        S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                        S::kGdnQkvDim, S::kGdnKeyDim,
                                                        S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err,
                                                        branch_b_commit, win_path_packed)) {
                        return false;
                    }
                }
            }
            if (!kernels::gdn_commit_conv_hist_all_layers(d_gdn_conv_hist_[0],
                                                          gdn_conv_layer_stride_floats_,
                                                          d_verify_gdn_conv_in_,
                                                          S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                          S::kGdnQkvDim, commit_stream_, err,
                                                          branch_b_commit, win_path_packed)) {
                return false;
            }
            if (!kernels::ple_commit_hist_window(d_ple_hist_, d_verify_ple_norm_, accepted, S::kHcStreamDim,
                                                 commit_stream_, err, branch_b_commit, win_path_packed)) {
                return false;
            }
            if (active_tree.has_branch()) {
                // Track C1: Restore post-anchor QSA indexer tail, compact winning tree path KV (if non-linear),
                // and replay winning path's saved indexer K rows in-place!
                if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[0], idx_tail_total_bytes_,
                                         commit_stream_, err)) {
                    return false;
                }
                const uint32_t n_move = accepted - 1u;
                if (n_move > 0u) {
                    const uint64_t path_always = active_tree.pack_path_to_always(win_leaf);
                    uint32_t qsa_i = 0u;
                    for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
                        if (!w_->layers[l].is_qsa) continue;
                        const auto kv = kv_view(qsa_i);
                        if (win_path_packed != 0ull) {
                            if (!kernels::qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr,
                                                                  base_pos, 0u, n_move, S::kQsaKvHeads, S::kQsaHeadDim,
                                                                  commit_stream_, err, kv, win_path_packed)) {
                                return false;
                            }
                        }
                        const float* saved_idx_k =
                            d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_i) * kMaxVerifyWindow * S::kIdxHeadDim;
                        if (!kernels::qsa_indexer_append_k_window(saved_idx_k, S::kIdxHeadDim, 0u, w_->layers[l].idx_k_ln,
                                                                  d_idx_tail_[qsa_i], nullptr,
                                                                  base_pos + 1, n_move, S::kIdxHeadDim, S::kQsaRopeDim,
                                                                  w_->config.rms_norm_eps, w_->config.rope_theta,
                                                                  nullptr, 0, 0, commit_stream_, err, kv, 0u, nullptr,
                                                                  rope_delta_, nullptr, TreeSpecDesc{}, path_always)) {
                            return false;
                        }
                        ++qsa_i;
                    }
                }
                pos_ = base_pos + static_cast<int32_t>(accepted);
                history_tokens_.resize(base_hist_size);
                history_tokens_.push_back(anchor_tok);
                for (uint32_t t = 0u; t < n_move; ++t) history_tokens_.push_back(win_drafts[t]);
                prev_tok1_ = base_prev1;
                prev_tok2_ = base_prev2;
                for (uint32_t t = 0u; t < accepted; ++t) {
                    prev_tok2_ = prev_tok1_;
                    prev_tok1_ = history_tokens_[base_hist_size + t];
                }
                if (win_branch == 1u) ++stats_.spec_branch_b_wins;
            } else if (branch_b_commit > 0u) {
                // Compact winning Branch B QSA KV slots + replay QSA indexer from exact post-anchor snapshot!
                if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[0], idx_tail_total_bytes_,
                                         commit_stream_, err)) {
                    return false;
                }
                const uint32_t n_move = accepted - 1u;
                uint32_t qsa_i = 0u;
                for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
                    if (!w_->layers[l].is_qsa) continue;
                    const auto kv = kv_view(qsa_i);
                    if (!kernels::qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr,
                                                          base_pos, V_A, n_move, S::kQsaKvHeads, S::kQsaHeadDim,
                                                          commit_stream_, err, kv)) {
                        return false;
                    }
                    const float* b_idx_k = d_verify_qsa_idx_k_ +
                                           (static_cast<size_t>(qsa_i) * kMaxVerifyWindow + V_A) * S::kIdxHeadDim;
                    if (!kernels::qsa_indexer_append_k_window(b_idx_k, S::kIdxHeadDim, 0u, w_->layers[l].idx_k_ln,
                                                              d_idx_tail_[qsa_i], nullptr,
                                                              base_pos + 1, n_move, S::kIdxHeadDim, S::kQsaRopeDim,
                                                              w_->config.rms_norm_eps, w_->config.rope_theta,
                                                              nullptr, 0, 0, commit_stream_, err, kv, 0u, nullptr,
                                                              rope_delta_)) {
                        return false;
                    }
                    ++qsa_i;
                }
                pos_ = base_pos + static_cast<int32_t>(accepted);
                history_tokens_.resize(base_hist_size);
                history_tokens_.push_back(anchor_tok);
                for (uint32_t t = 0u; t < n_move; ++t) history_tokens_.push_back(branch_b_ids[t]);
                prev_tok1_ = base_prev1;
                prev_tok2_ = base_prev2;
                for (uint32_t t = 0u; t < accepted; ++t) {
                    prev_tok2_ = prev_tok1_;
                    prev_tok1_ = history_tokens_[base_hist_size + t];
                }
                ++stats_.spec_branch_b_wins;
            } else if (accepted < V) {
                if (!rollback_verify_state(accepted, base_pos, base_prev1, base_prev2, base_hist_size, verify_ids,
                                           commit_stream_, err)) {
                    return false;
                }
            }
            if (lg_capturing_ && lg_layer_ == kLgSlotCommit && !layer_graph_end_launch(err)) return false;
            if (!cuda_event_record(ev_commit_done_, commit_stream_, err)) return false;
            commit_pending_ = true;
            return true;
        };
        if (!launch_deferred_commit()) {
            layer_graph_abort();
            std::string ignore_err;
            (void) cuda_stream_sync(commit_stream_, ignore_err);
            commit_pending_ = false;
            return false;
        }
        g_round_trace.xm(21);
        ngram_index_range(base_hist_size, base_hist_size + accepted);
        round_rollback_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_r0).count();
        stats_.prof_dflash_rollback_ms += round_rollback_ms;
    }

    // 6. Track C2: Defer committing `accepted` real target taps into DFlash2's KV ring so they fuse into
    //    the next round's draft() CUDA Graph (zero loose commit launches when EXTENSA_STOCH_TREE=1)!
    const auto t_c0 = Clock::now();
    if (!drafter_->defer_commit(accepted, base_pos, stream_, err, branch_b_commit, win_path_packed)) return false;
    const double round_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_c0).count();
    g_round_trace.mark(RoundTrace::hC1);
    stats_.prof_dflash_commit_ms += round_commit_ms;

    // Phase 10A + Track B2 + Phase 14B: Update online speculative draft-width cost model & SAM-skip adaptive controller!
    if (drafter_) {
        const float draft_ov_ms = static_cast<float>(round_draft_ms + round_rollback_ms + round_commit_ms);
        const bool update_acc = (!ngram_hit && !constrained_active && !stopped_on_draft_eos &&
                                 (active_tree.has_branch() || win_branch == 0u || stoch_kcand32_enabled()));
        uint32_t obs_drafts = n_draft_verify;
        float path_probs[kMaxVerifyWindow]{};
        float path_cexp[kMaxVerifyWindow]{};
        const float* obs_probs = draft_probs;
        const float* obs_cexp = draft_conf_exp;
        if (active_tree.has_branch()) {
            const uint32_t max_d = active_tree.depth[win_leaf];
            const uint8_t cm = active_tree.child_mask[win_leaf] &
                               static_cast<uint8_t>((1u << active_tree.n_nodes) - 1u);
            obs_drafts = (cm != 0u) ? std::min<uint32_t>(max_d + 1u, n_draft_verify) : max_d;
            for (uint32_t k = 0u; k < max_d && k < kMaxVerifyWindow; ++k) {
                const uint32_t node = active_tree.anc(win_leaf, k + 1u);
                path_probs[k] = (node > 0u && node - 1u < kMaxVerifyWindow) ? draft_probs[node - 1u] : 0.0f;
                path_cexp[k] = (node > 0u && node - 1u < kMaxVerifyWindow) ? draft_conf_exp[node - 1u] : 0.0f;
            }
            if (cm != 0u && max_d < kMaxVerifyWindow) {
                uint32_t rc = 0u;
                while (rc < TreeSpecDesc::kMaxNodes && ((cm >> rc) & 1u) == 0u) ++rc;
                if (rc > 0u && rc - 1u < kMaxVerifyWindow) {
                    path_probs[max_d] = draft_probs[rc - 1u];
                    path_cexp[max_d] = draft_conf_exp[rc - 1u];
                }
            }
            obs_probs = path_probs;
            obs_cexp = path_cexp;
        }
        // Isolate DFlash2 SpecCostModel from wide V=16 SAM-skip / suffix-cache lookup rounds so
        // lookup verify timings never pollute DFlash2 cost slopes (and T>0 lookups never pollute greedy!).
        const bool isolate_cost_model = (ngram_hit && suffix_stoch_guard_enabled());
        if (!isolate_cost_model) {
            drafter_->cost_model(has_stochastic_draft).observe_round(
                V, obs_drafts, matched_drafts,
                update_acc ? obs_probs : nullptr,
                ngram_hit ? 0.0f : draft_ov_ms,
                static_cast<float>(round_verify_ms),
                static_cast<float>(round_cpu_ms),
                update_acc,
                update_acc ? obs_cexp : nullptr);
        }
        if (SpecTrace::get().on()) {
            SpecTraceRound tr{};
            tr.temperature = params.temperature;
            tr.top_p = params.top_p;
            tr.pos = base_pos;
            tr.stochastic = has_stochastic_draft ? 1u : 0u;
            tr.ngram = ngram_hit ? 1u : 0u;
            tr.tree = active_tree.has_branch() ? 1u : 0u;
            tr.v_rule = trace_v_rule;
            tr.v_a = V_A;
            tr.v_b = V_B;
            tr.n_draft = n_draft_verify;
            tr.matched = matched_drafts;
            tr.win_branch = win_branch;
            tr.eos = stopped_on_draft_eos ? 1u : 0u;
            tr.verify_ms = static_cast<float>(round_verify_ms);
            tr.cpu_ms = static_cast<float>(round_cpu_ms);
            tr.draft_ms = static_cast<float>(round_draft_ms);
            tr.cm_draft_ms = trace_cm[0];
            tr.cm_fixed_ms = trace_cm[1];
            tr.cm_var_ms = trace_cm[2];
            for (uint32_t j = 0u; j < kSpecTraceSlots; ++j) {
                tr.dp[j] = draft_probs[j];
                tr.conf[j] = draft_conf[j];
                tr.cexp[j] = draft_conf_exp[j];
                tr.calq[j] = trace_calq[j];
                tr.ratio[j] = (use_gpu_accept_ran && j < 8u) ? h_verify_res_->slot_ratio[j] : -1.0f;
            }
            for (uint32_t j = 0u; j < kSpecTraceSlots; ++j) {
                tr.tok[j] = trace_x.tok[j];
                tr.ml[j] = trace_x.ml[j];
                tr.top1[j] = trace_x.top1[j];
                tr.ent[j] = trace_x.ent[j];
            }
            tr.ml_anchor = trace_x.ml_anchor;
            SpecTrace::get().write(tr);
        }
        const bool is_stoch_req = (params.temperature > 0.0f);
        if (sam_skip_used) {
            drafter_->sam_skip(is_stoch_req).observe_skip(n_draft_verify, matched_drafts);
        } else if (suffix_cache_used && suffix_stoch_guard_enabled()) {
            // Feed skipped suffix-cache rounds cleanly into adaptive cooldown/momentum accounting.
            drafter_->sam_skip(is_stoch_req).tick_dflash_round();
        } else if (!ngram_hit) {
            if (win_branch == 1u && sam_alt_len > 0u && matched_drafts >= 2u) {
                drafter_->sam_skip(is_stoch_req).observe_branch_b_win(matched_drafts);
            } else {
                drafter_->sam_skip(is_stoch_req).tick_dflash_round();
            }
        }
    }

    g_round_trace.xm(23);
    // Update Cross-Request Suffix Cache online calibration & record completed request output into ring buffer.
    if (suffix_prop.count > 0u || suffix_cache_used) {
        suffix_cache_.observe(out_tokens.data(), static_cast<uint32_t>(out_tokens.size()));
    }
    bool hit_eos_out = stopped_on_draft_eos;
    for (int32_t t : out_tokens) {
        if (t == S::kEosTokenId || t == S::kEotTokenId) {
            hit_eos_out = true;
            break;
        }
        if (t >= 0) suffix_req_buf_.push_back(t);
    }
    suffix_req_last_pos_ = pos_;
    if (hit_eos_out && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }

    // Feed newly emitted tokens into dynamic draft supplement + online vocab widening hysteresis
    if (drafter_) {
        const uint32_t cur_lim = drafter_->draft_vocab_limit();
        static ::extensa::EnvOnce kEnv_draft_vocab{"EXTENSA_DRAFT_VOCAB"};
        if (cur_lim > 0u && !kEnv_draft_vocab.get()) {
            ++draft_oov_rounds_;
            if (!stopped_on_draft_eos && matched_drafts < n_draft_verify &&
                bonus_tok >= static_cast<int32_t>(cur_lim) &&
                bonus_tok < static_cast<int32_t>(DFlash2Drafter::kSpecialBase) &&
                !drafter_->in_supplement(bonus_tok)) {
                ++draft_oov_rej_;
            }
            if (draft_oov_rounds_ >= 24u) {
                if (draft_oov_rej_ >= 10u) {
                    const uint32_t next_lim = (cur_lim < 81920u) ? 81920u : 0u;
                    drafter_->set_draft_vocab_limit(next_lim);
                }
                draft_oov_rej_ = 0;
                draft_oov_rounds_ = 0;
            }
        }
        drafter_->add_supplement_tokens(out_tokens.data(), static_cast<uint32_t>(out_tokens.size()));
    }

    g_round_trace.xm(24);
    ++stats_.spec_rounds;
    stats_.spec_drafted += n_draft_verify;
    stats_.spec_accepted += (accepted - 1u);
    if (g_round_trace.on()) {
        auto& rt = g_round_trace;
        rt.mark(RoundTrace::hEnd);
        char buf[640];
        int n = std::snprintf(buf, sizeof(buf), "R %.0f %d %u %u %u %d %u %u %.0f %.0f %.0f %.0f %llu %llu %.0f %llu %.0f |",
                              std::chrono::duration<double, std::micro>(rt.t0 - rt.tbase).count(), base_pos, V,
                              matched_drafts, accepted, params.temperature > 0.0f ? 1 : 0, ngram_hit ? 1u : 0u,
                              rt.umiss, rt.cpu_us, rt.rw_us, rt.l0_rw_us, rt.ple_us,
                              static_cast<unsigned long long>(stats_.ple_ssd_reads - rt.ple_reads0),
                              static_cast<unsigned long long>(stats_.ple_ram_hits - rt.ple_hits0),
                              (stats_.ple_io_ms - rt.ple_io0) * 1000.0,
                              static_cast<unsigned long long>(stats_.round_promos_launched - rt.promos0), rt.q8w_us);
        if (n > 0 && n < static_cast<int>(sizeof(buf)) - 96) {
            // Appended after q8w: evictions, tail promotions, tail CPU experts, process page faults, active slots.
            n -= 2;  // drop " |"
            n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " %llu %llu %u %llu %u |",
                               static_cast<unsigned long long>(stats_.expert_evictions - rt.ev0),
                               static_cast<unsigned long long>(stats_.tail_promos - rt.tp0), rt.utail,
                               static_cast<unsigned long long>(compat::process_page_fault_count() - rt.pf0),
                               active_expert_slots_);
        }
        for (int i = 0; i < RoundTrace::kNumHost && n > 0 && n < static_cast<int>(sizeof(buf)) - 16; ++i) {
            n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " %.0f", rt.h[i]);
        }
        rt.x[25] = static_cast<double>(::extensa::env_uncached_reads().load(std::memory_order_relaxed) - rt.env0);
        std::string xl = "X";
        for (int i = 0; i < RoundTrace::kNumX; ++i) {
            char xb[24];
            std::snprintf(xb, sizeof(xb), " %.0f", rt.x[i]);
            xl += xb;
        }
        xl += "\n";
        {
            // C line: cycle flag, rule window, verified rows (V, V_A, V_B), cost model t(2)/t(8) at decision time,
            // draft+rollback+commit ms, verify ms, CPU-expert ms, matched drafts, accepted, ngram, stochastic draft,
            // winning branch (0 = A), tree round. First field: 1 = forced cycle window, 2 = forced full window.
            char cb[256];
            const int cn = std::snprintf(cb, sizeof(cb), "C %d %u %u %u %u %.2f %.2f %.3f %.3f %.3f %u %u %d %d %u %d\n",
                                         w_cycle_kind, trace_v_rule, V, V_A, V_B, diag_lin_t2, diag_lin_t8,
                                         round_draft_ms + round_rollback_ms + round_commit_ms, round_verify_ms,
                                         round_cpu_ms, matched_drafts, accepted, ngram_hit ? 1 : 0,
                                         has_stochastic_draft ? 1 : 0, win_branch,
                                         active_tree.has_branch() ? 1 : 0);
            rt.cline.assign(cb, cn > 0 ? static_cast<size_t>(cn) : 0u);
        }
        rt.pend = xl;
        rt.pend.append(buf, n > 0 ? static_cast<size_t>(n) : 0u);
        rt.pend += " |";
        rt.active = false;
        rt.t_end_abs = Clock::now();
    }
    return true;
}


}  // namespace extensa::models::qwen4_moe


// ---------------------------------------------------------------------------------------------------------
// EXTENSA_CPU_CHECK=1|2 (diagnostic, off by default). For every CPU-computed expert in decode/verify, recompute it on
// the GPU path that would have served it from VRAM (sm_61 q8 dp4a grouped kernel, or nvfp4_experts_topk in the
// single-token path), compare element-wise (bitwise), and accumulate statistics. Mode 2 additionally substitutes the
// GPU values for the CPU values (so a token stream can be compared with mode 1 to see whether the argmax ever changes).
// ---------------------------------------------------------------------------------------------------------
namespace extensa::models::qwen4_moe {

namespace {
inline float chk_h2f(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, bits;
    if (e == 0) {
        if (m == 0) bits = sign;
        else { e = 127 - 15 + 1; while (!(m & 1024u)) { m <<= 1; --e; } m &= 1023u; bits = sign | (e << 23) | (m << 13); }
    } else if (e == 31) bits = sign | 0x7F800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
inline uint16_t chk_f2h(float v) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT), 0));
}
inline bool chk_bits_ne(float a, float b) { uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); return x != y; }
// Opt-in per-copy diagnostics for the check-mode H2D copies (EXTENSA_CPU_CHECK_DEBUG). Default behaviour is
// unchanged: this only ever runs when EXTENSA_CPU_CHECK is already set, and prints only when the debug var is set.
inline bool chk_dbg() {
    static const bool on = []() {
        const char* v = std::getenv("EXTENSA_CPU_CHECK_DEBUG");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
inline bool chk_h2d(const char* tag, void* dst, const void* src, uint64_t bytes, void* stream, std::string& err) {
    if (chk_dbg())
        std::fprintf(stderr, "[cpu_check] H2D %s dst=%p src=%p bytes=%llu stream=%p\n", tag, dst, src,
                     (unsigned long long) bytes, stream);
    if (!cuda_copy_h2d_async(dst, src, bytes, stream, err)) {
        if (chk_dbg())
            std::fprintf(stderr, "[cpu_check] H2D %s FAILED: %s\n", tag, err.c_str());
        return false;
    }
    return true;
}
}  // namespace

bool Qwen4Engine::cpu_check_alloc(std::string& err) {
    using S = Qwen4A3BShape;
    if (d_chk_stage_ != nullptr) return true;
    void* p = nullptr;
    if (!cuda_malloc_dev(&p, S::kExpertSlotBytes + 256u, err)) return false;
    d_chk_stage_ = static_cast<uint8_t*>(p);
    if (!cuda_malloc_dev(&p, 6144u, err)) return false;
    d_chk_meta_ = static_cast<uint8_t*>(p);
    if (!cuda_malloc_dev(&p, 16u * S::kHiddenSize * sizeof(float), err)) return false;
    d_chk_out_ = static_cast<float*>(p);
    if (!cuda_malloc_dev(&p, 16u * S::kMoeInter * sizeof(float) * 8u, err)) return false;
    d_chk_inter_ = static_cast<float*>(p);
    void* bp = nullptr;
    if (!cuda_alloc_pinned_small(bp, S::kExpertSlotBytes, err)) return false;
    h_chk_bounce_ = static_cast<uint8_t*>(bp);
    return true;
}

// Mirrors the engine's promotion-path rule (engine_decode.cpp is_range_fully_pinned -> direct
// copy_h2d_async, else memcpy into a pinned bounce): the check-mode stage copies hit slots in the
// unpinned tail / across slab boundaries of the partial-pin arena, and raw cudaMemcpyAsync(H2D)
// from registered+pageable memory is rejected with "invalid argument" on this driver.
bool Qwen4Engine::chk_stage(const uint8_t* sl, std::string& err) {
    using S = Qwen4A3BShape;
    auto& pe = w_->pinned_experts;
    const auto* hb = pe.host_base();
    const uint64_t off = static_cast<uint64_t>(sl - hb);
    const bool direct = pe.is_range_fully_pinned(off, S::kExpertSlotBytes);
    if (chk_dbg())
        std::fprintf(stderr, "[cpu_check] stage off=%llu direct=%d\n", (unsigned long long) off, (int) direct);
    if (direct) return pe.copy_h2d_async(d_chk_stage_, off, S::kExpertSlotBytes, stream_, err);
    std::memcpy(h_chk_bounce_, sl, S::kExpertSlotBytes);
    return chk_h2d("stage-bounce", d_chk_stage_, h_chk_bounce_, S::kExpertSlotBytes, stream_, err);
}

void Qwen4Engine::cpu_check_report(const char* why) const {
    if (chk_.vals == 0 && chk_.g_vals == 0) return;
    const double l2 = (chk_.sum_l2den > 0.0) ? std::sqrt(chk_.sum_l2num / chk_.sum_l2den) : 0.0;
    std::fprintf(stderr,
                 "[cpu_check %s] experts=%llu cpu_vs_gpu: vals=%llu differing=%llu (%.4f%%) max_abs=%.3e max_rel_elem=%.3e "
                 "max_rel_vec=%.3e rel_L2=%.3e f16_return_lossy=%llu | gpu_self: vals=%llu per_token_vs_batched_diff=%llu "
                 "(max_abs %.3e) tc8_vs_tc16_diff=%llu (max_abs %.3e)\n",
                 why, (unsigned long long) chk_.experts, (unsigned long long) chk_.vals, (unsigned long long) chk_.diff,
                 chk_.vals ? 100.0 * static_cast<double>(chk_.diff) / static_cast<double>(chk_.vals) : 0.0, chk_.max_abs,
                 chk_.max_rel, chk_.max_rel_vec, l2, (unsigned long long) chk_.diff_f16, (unsigned long long) chk_.g_vals,
                 (unsigned long long) chk_.g_diff_tok, chk_.g_max_abs_tok, (unsigned long long) chk_.g_diff_var,
                 chk_.g_max_abs_var);
    std::fflush(stderr);
}

// EXTENSA_LAYER_GRAPH (default on; =0 runs every verify launch eagerly). On WDDM each eager launch costs the GPU
// ~3-4 us of its own between kernels (launch micro-benchmark, logs/graphs), so a layer of ~15 small kernels runs as one
// graph. The segment is captured every round, so the graph holds exactly the launches the eager code would make;
// cudaGraphExecUpdate moves an instantiated exec to the new parameters (window size, positions, pointers), and an
// exec is instantiated only when no cached one of the layer accepts the captured topology.
bool layer_graph_enabled() {
    static ::extensa::EnvOnce kEnv{"EXTENSA_LAYER_GRAPH"};
    const char* e = kEnv.get();
    return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
}

// EXTENSA_LMHEAD_GRAPH=1 (opt-in; with EXTENSA_LAYER_GRAPH on): the verify's final HC read + lm_head launches (6 nodes,
// no host sync inside) are captured and replayed as one graph per verify call. Off by default: no gain measured
// (in-process step +0.2% and -0.3%, se 0.2-0.4, two screens; see GRAPHS2.md).
bool lmhead_graph_enabled() {
    static ::extensa::EnvOnce kEnv{"EXTENSA_LMHEAD_GRAPH"};
    const char* e = kEnv.get();
    return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
}

// EXTENSA_TAIL_GRAPH (default on, =0 eager): with EXTENSA_LAYER_GRAPH on, each verify layer's MoE tail after the CPU dispatch
// (routed-sum flush, CPU-result copy kernel, fused combine) is captured and replayed as one small graph; all layers
// share one exec cache (same topology, per-layer parameters through cudaGraphExecUpdate).
bool tail_graph_enabled() {
    static ::extensa::EnvOnce kEnv{"EXTENSA_TAIL_GRAPH"};
    const char* e = kEnv.get();
    return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
}

// EXTENSA_COMMIT_GRAPH=1 (opt-in; with EXTENSA_LAYER_GRAPH on): the per-round deferred commit on commit_stream_ (GDN
// state / conv history / PLE history / KV commit kernels, idx-tail restore; 4 nodes) is captured and replayed as one
// graph. Off by default: in-process step +0.3% (two screens, se 0.2-0.4; see GRAPHS2.md).
bool commit_graph_enabled() {
    static ::extensa::EnvOnce kEnv{"EXTENSA_COMMIT_GRAPH"};
    const char* e = kEnv.get();
    return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
}

bool Qwen4Engine::layer_graph_begin(uint32_t layer, std::string& err, void* stream) {
    if (ev_lg_join_ == nullptr && !cuda_event_create_disable_timing(ev_lg_join_, err)) return false;
    lg_cap_stream_ = (stream != nullptr) ? stream : stream_;
    if (!cuda_stream_begin_capture(lg_cap_stream_, err)) return false;
    cuda_capture_external_events(true);
    lg_capturing_ = true;
    lg_fork_stream_ = nullptr;
    lg_layer_ = layer < 64u ? layer : 63u;
    return true;
}

bool Qwen4Engine::layer_graph_end_launch(std::string& err) {
    if (!lg_capturing_) return true;
    lg_capturing_ = false;
    cuda_capture_external_events(false);
    if (lg_fork_stream_ != nullptr) {
        // join the forked q8 branch back into the capture origin (the graph ends after both branches)
        void* fs = lg_fork_stream_;
        lg_fork_stream_ = nullptr;
        if (!cuda_event_record_internal(ev_lg_join_, fs, err) || !cuda_stream_wait_event(lg_cap_stream_, ev_lg_join_, err)) {
            void* g = nullptr;
            std::string e2;
            (void) cuda_stream_end_capture_graph(lg_cap_stream_, g, e2);
            cuda_graph_destroy(g);
            lg_failed_ = true;
            return false;
        }
    }
    void* g = nullptr;
    if (!cuda_stream_end_capture_graph(lg_cap_stream_, g, err)) {
        lg_failed_ = true;
        err = "EXTENSA_LAYER_GRAPH capture failed (set EXTENSA_LAYER_GRAPH=0): " + err;
        return false;
    }
    LayerGraphSlot& sl = lg_slots_[lg_layer_];
    ++lg_tick_;
    int use = -1;
    for (int tries = 0; tries < 4 && use < 0; ++tries) {  // most recently used exec first
        int best = -1;
        for (int i = 0; i < 4; ++i) {
            if (sl.exec[i] == nullptr || sl.age[i] == 0u) continue;
            if (best < 0 || sl.age[i] > sl.age[best]) best = i;
        }
        if (best < 0) break;
        if (cuda_graph_exec_update(sl.exec[best], g)) {
            use = best;
            ++lg_updates_;
        } else {
            sl.age[best] = 0u;  // skip in this search; restored below if kept
        }
    }
    // restore ages of refused (still valid) execs so they stay in the LRU order
    for (int i = 0; i < 4; ++i) {
        if (sl.exec[i] != nullptr && sl.age[i] == 0u && i != use) sl.age[i] = 1u;
    }
    if (use < 0) {
        int victim = 0;
        for (int i = 0; i < 4; ++i) {
            if (sl.exec[i] == nullptr) { victim = i; break; }
            if (sl.age[i] < sl.age[victim]) victim = i;
        }
        if (sl.exec[victim] != nullptr) {
            // the victim may still be queued from an earlier layer call: only the stream order guards it
            if (!cuda_stream_sync(lg_cap_stream_, err)) { cuda_graph_destroy(g); return false; }
            cuda_graph_exec_destroy(sl.exec[victim]);
            sl.exec[victim] = nullptr;
        }
        if (!cuda_graph_instantiate(g, sl.exec[victim], err)) {
            cuda_graph_destroy(g);
            lg_failed_ = true;
            err = "EXTENSA_LAYER_GRAPH instantiate failed (set EXTENSA_LAYER_GRAPH=0): " + err;
            return false;
        }
        use = victim;
        ++lg_instantiations_;
        ++sl.insts;
    }
    sl.age[use] = lg_tick_;
    {
        const size_t nn = cuda_graph_node_count(g);
        lg_nodes_ += nn;
        sl.nodes += nn;
        ++sl.launches;
    }
    cuda_graph_destroy(g);
    ++lg_launches_;
    return cuda_graph_launch(sl.exec[use], lg_cap_stream_, err);
}

void Qwen4Engine::layer_graph_abort() {
    if (!lg_capturing_) return;
    lg_capturing_ = false;
    cuda_capture_external_events(false);
    std::string e;
    if (lg_fork_stream_ != nullptr) {
        (void) cuda_event_record_internal(ev_lg_join_, lg_fork_stream_, e);
        (void) cuda_stream_wait_event(lg_cap_stream_, ev_lg_join_, e);
        lg_fork_stream_ = nullptr;
    }
    void* g = nullptr;
    (void) cuda_stream_end_capture_graph(lg_cap_stream_, g, e);  // an error path left the segment: drop its launches
    cuda_graph_destroy(g);
}

void Qwen4Engine::layer_graph_release() {
    layer_graph_abort();
    for (auto& sl : lg_slots_) {
        for (int i = 0; i < 4; ++i) {
            cuda_graph_exec_destroy(sl.exec[i]);
            sl.exec[i] = nullptr;
            sl.age[i] = 0u;
        }
    }
    if (ev_lg_join_ != nullptr) {
        cuda_event_destroy(ev_lg_join_);
        ev_lg_join_ = nullptr;
    }
}

void Qwen4Engine::finish_cpu_async() {
    if (!cpu_pool_.async_pending()) return;
    const double ms = cpu_pool_.finish_async();
    stats_.miss_h2d_ms += ms;
    if (g_round_trace.on()) g_round_trace.cpu_us += ms * 1000.0;
    if (g_round_trace.hon && g_round_trace.on() && g_round_trace.cpu_layer < 64u)
        g_round_trace.lh[g_round_trace.cpu_layer][5] = static_cast<float>(ms * 1000.0);
    if (h_cpu_done_flag_ != nullptr && h_cpu_done_flag_[1] != 0u) {
        std::fprintf(stderr, "[extensa] warning: GPU wait for CPU expert result %u timed out\n", h_cpu_done_flag_[1]);
        h_cpu_done_flag_[1] = 0u;
    }
}

bool Qwen4Engine::cpu_check_batch(const uint8_t* const* m_slots, const uint32_t* m_off, const uint32_t* m_cnt, uint32_t n,
                                  const uint32_t* m_ptok, const float* m_pw, uint32_t batch, bool q8_path,
                                  std::string& err) {
    using S = Qwen4A3BShape;
    constexpr uint32_t H = S::kHiddenSize;
    if (!blas_.is_sm61()) { err = "EXTENSA_CPU_CHECK batch path requires sm_61"; return false; }
    if (!cpu_check_alloc(err)) return false;
    static thread_local std::vector<float> cpu_f32(16u * H), gpu_a(16u * H), gpu_b(16u * H), gpu_c(16u * H), sum_gpu(16u * H);
    static thread_local std::vector<uint16_t> cpu_f16(16u * H), sum_f16(16u * H);
    static thread_local std::vector<uint8_t> hmeta(6144u);
    const uint32_t ng = H >> 4;
    const size_t q8_even_bytes = static_cast<size_t>(batch) * ng * 8u;
    const size_t q8_odd_off = q8_even_bytes;
    const size_t q8_bias_off = q8_even_bytes * 2u;
    const size_t q8_scale_off = q8_bias_off + static_cast<size_t>(batch) * ng * sizeof(int32_t);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + 16384u);
    if (cpu_check_mode_ == 2u) std::fill(sum_gpu.begin(), sum_gpu.begin() + static_cast<size_t>(batch) * H, 0.0f);

    auto gpu_run = [&](const uint32_t* toks, const float* ws, uint32_t cnt, uint32_t batch_arg, float* out_host) -> bool {
        std::fill(hmeta.begin(), hmeta.end(), uint8_t{0});
        *reinterpret_cast<const uint8_t**>(hmeta.data()) = d_chk_stage_;
        reinterpret_cast<uint32_t*>(hmeta.data() + 2048)[0] = 0u;
        reinterpret_cast<uint32_t*>(hmeta.data() + 3072)[0] = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            reinterpret_cast<uint32_t*>(hmeta.data() + 4096)[i] = toks[i];
            reinterpret_cast<float*>(hmeta.data() + 5120)[i] = ws[i];
        }
        if (!chk_h2d("batch-meta", d_chk_meta_, hmeta.data(), 6144u, stream_, err)) return false;
        auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
        const size_t x_q8_bytes = ((static_cast<size_t>(batch_arg) * H) + 255ull) & ~255ull;
        auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
        if (!ops::nvfp4_experts_batch_grouped_q8(
                reinterpret_cast<const uint8_t* const*>(d_chk_meta_), reinterpret_cast<const uint32_t*>(d_chk_meta_ + 2048),
                reinterpret_cast<const uint32_t*>(d_chk_meta_ + 3072), 1u, reinterpret_cast<const uint32_t*>(d_chk_meta_ + 4096),
                reinterpret_cast<const float*>(d_chk_meta_ + 5120), d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc,
                d_chk_out_, batch_arg, H, S::kMoeInter, S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream_, err, /*zero_out=*/true, /*x_q8_ready=*/false)) {
            return false;
        }
        if (!cuda_copy_d2h_async(out_host, d_chk_out_, static_cast<uint64_t>(batch_arg) * H * sizeof(float), stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    };

    for (uint32_t u = 0; u < n; ++u) {
        const uint32_t off = m_off[u], cnt = m_cnt[u];
        const uint8_t* sl = m_slots[u];
        uint32_t zero_off = 0u, cnt1 = cnt;
        if (q8_path) {
            cpu_pool_.run_grouped_misses_q8_f16(
                &sl, &zero_off, &cnt1, 1u, m_ptok + off, m_pw + off, reinterpret_cast<const int8_t*>(h_b_q8_pkt_),
                reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off),
                reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off),
                reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off), cpu_f32.data(), cpu_f16.data(), batch, H,
                S::kMoeInter, S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff,
                S::kDownScaleOff, S::kMetaOff, nullptr);
        } else {
            cpu_pool_.run_grouped_misses(&sl, &zero_off, &cnt1, 1u, m_ptok + off, m_pw + off, h_b_mixed_, cpu_f32.data(),
                                         batch, H, S::kMoeInter, S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff,
                                         S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, nullptr);
        }
        if (!chk_stage(sl, err)) return false;
        // (c) other kernel template (TC_MAX 16 instead of 8): only reachable when real batch <= 8.
        const bool have_c = (batch <= 8u);
        if (have_c && !gpu_run(m_ptok + off, m_pw + off, cnt, 9u, gpu_c.data())) return false;
        // (a) reference: all pairs of this expert together, batch as in the real round.
        if (!gpu_run(m_ptok + off, m_pw + off, cnt, batch, gpu_a.data())) return false;
        // (b) every pair alone (cnt = 1) -> batch-size / tile-count independence of the GPU kernel.
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t t = m_ptok[off + i];
            // re-stage the slot is unnecessary; d_chk_stage_ still holds it.
            if (!gpu_run(m_ptok + off + i, m_pw + off + i, 1u, batch, gpu_b.data())) return false;
            for (uint32_t r = 0; r < H; ++r) {
                const float a = gpu_a[static_cast<size_t>(t) * H + r], b = gpu_b[static_cast<size_t>(t) * H + r];
                ++chk_.g_vals;
                if (chk_bits_ne(a, b)) {
                    ++chk_.g_diff_tok;
                    chk_.g_max_abs_tok = std::max(chk_.g_max_abs_tok, static_cast<double>(std::fabs(a - b)));
                }
                if (have_c) {
                    const float c = gpu_c[static_cast<size_t>(t) * H + r];
                    if (chk_bits_ne(a, c)) {
                        ++chk_.g_diff_var;
                        chk_.g_max_abs_var = std::max(chk_.g_max_abs_var, static_cast<double>(std::fabs(a - c)));
                    }
                }
            }
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t t = m_ptok[off + i];
            const float* g = gpu_a.data() + static_cast<size_t>(t) * H;
            const float* c = cpu_f32.data() + static_cast<size_t>(t) * H;
            float amax = 0.0f;
            for (uint32_t r = 0; r < H; ++r) amax = std::max(amax, std::fabs(g[r]));
            double vmax_abs = 0.0;
            for (uint32_t r = 0; r < H; ++r) {
                ++chk_.vals;
                const double d = std::fabs(static_cast<double>(c[r]) - static_cast<double>(g[r]));
                if (chk_bits_ne(c[r], g[r])) ++chk_.diff;
                chk_.max_abs = std::max(chk_.max_abs, d);
                vmax_abs = std::max(vmax_abs, d);
                if (std::fabs(g[r]) > 1e-3f * amax) chk_.max_rel = std::max(chk_.max_rel, d / std::fabs(g[r]));
                chk_.sum_l2num += d * d;
                chk_.sum_l2den += static_cast<double>(g[r]) * g[r];
                if (q8_path && chk_bits_ne(chk_h2f(cpu_f16[static_cast<size_t>(t) * H + r]), c[r])) ++chk_.diff_f16;
            }
            if (amax > 0.0f) chk_.max_rel_vec = std::max(chk_.max_rel_vec, vmax_abs / amax);
        }
        ++chk_.experts;
        if (cpu_check_mode_ == 2u) {
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t t = m_ptok[off + i];
                for (uint32_t r = 0; r < H; ++r) sum_gpu[static_cast<size_t>(t) * H + r] += gpu_a[static_cast<size_t>(t) * H + r];
            }
        }
    }
    if (cpu_check_mode_ == 2u) {
        std::memcpy(h_b_cpu_out_, sum_gpu.data(), static_cast<size_t>(batch) * H * sizeof(float));
        if (q8_path) {
            for (size_t i = 0; i < static_cast<size_t>(batch) * H; ++i) h_b_cpu_out_f16_[i] = chk_f2h(sum_gpu[i]);
        }
    }
    if ((++chk_.layer_calls % 4000u) == 0u) cpu_check_report("progress");
    return true;
}

bool Qwen4Engine::cpu_check_single(const uint8_t* const* slots, const float* w, uint32_t n, std::string& err) {
    using S = Qwen4A3BShape;
    constexpr uint32_t H = S::kHiddenSize;
    if (!cpu_check_alloc(err)) return false;
    static thread_local std::vector<float> cpu_o(H), gpu_o(H), sum_gpu(H);
    static thread_local std::vector<uint8_t> hmeta(512u);
    if (cpu_check_mode_ == 2u) std::fill(sum_gpu.begin(), sum_gpu.end(), 0.0f);
    for (uint32_t k = 0; k < n; ++k) {
        cpu_pool_.run_experts(&slots[k], &w[k], 1u, h_mixed_, cpu_o.data(), H, S::kMoeInter, S::kGateDataOff, S::kGateScaleOff,
                              S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
        if (!chk_stage(slots[k], err)) return false;
        std::fill(hmeta.begin(), hmeta.end(), uint8_t{0});
        *reinterpret_cast<const uint8_t**>(hmeta.data()) = d_chk_stage_;
        *reinterpret_cast<float*>(hmeta.data() + 256) = w[k];
        if (!chk_h2d("single-meta", d_chk_meta_, hmeta.data(), 512u, stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(reinterpret_cast<const uint8_t* const*>(d_chk_meta_),
                                     reinterpret_cast<const float*>(d_chk_meta_ + 256), d_mixed_, d_chk_inter_, d_chk_out_,
                                     1u, H, S::kMoeInter, S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                                     S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream_, err)) {
            return false;
        }
        if (!cuda_copy_d2h_async(gpu_o.data(), d_chk_out_, H * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        float amax = 0.0f;
        for (uint32_t r = 0; r < H; ++r) amax = std::max(amax, std::fabs(gpu_o[r]));
        double vmax_abs = 0.0;
        for (uint32_t r = 0; r < H; ++r) {
            ++chk_.vals;
            const double d = std::fabs(static_cast<double>(cpu_o[r]) - static_cast<double>(gpu_o[r]));
            if (chk_bits_ne(cpu_o[r], gpu_o[r])) ++chk_.diff;
            chk_.max_abs = std::max(chk_.max_abs, d);
            vmax_abs = std::max(vmax_abs, d);
            if (std::fabs(gpu_o[r]) > 1e-3f * amax) chk_.max_rel = std::max(chk_.max_rel, d / std::fabs(gpu_o[r]));
            chk_.sum_l2num += d * d;
            chk_.sum_l2den += static_cast<double>(gpu_o[r]) * gpu_o[r];
        }
        if (amax > 0.0f) chk_.max_rel_vec = std::max(chk_.max_rel_vec, vmax_abs / amax);
        ++chk_.experts;
        if (cpu_check_mode_ == 2u) for (uint32_t r = 0; r < H; ++r) sum_gpu[r] += gpu_o[r];
    }
    if (cpu_check_mode_ == 2u) std::memcpy(h_cpu_moe_out_, sum_gpu.data(), H * sizeof(float));
    if ((++chk_.layer_calls % 4000u) == 0u) cpu_check_report("progress/single");
    return true;
}

}  // namespace extensa::models::qwen4_moe
