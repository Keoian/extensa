#include "extensa/core/auto_config.hpp"
#include "extensa/core/env_once.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#ifdef EXTENSA_MODEL_INKLING2_MINI
#include "extensa/models/inkling2_mini/config.hpp"
#include "extensa/models/inkling2_mini/engine.hpp"
#include "extensa/models/inkling2_mini/weights.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

enum class ModelArch : uint8_t {
    Unknown = 0,
    Qwen4Moe = 1,
    Inkling2Mini = 2,
};

ModelArch detect_model_arch(const std::string& model_dir, std::string& raw_type, std::string& err) {
    const auto parsed = extensa::json::parse_file(model_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse " + model_dir + "/config.json: " + parsed.error;
        return ModelArch::Unknown;
    }
    const auto& root = parsed.value;
    if (const auto* mt = root.get("model_type"); mt && mt->is_string()) {
        raw_type = mt->as_string();
    } else if (const auto* tc = root.get("text_config"); tc && tc->is_object()) {
        if (const auto* tmt = tc->get("model_type"); tmt && tmt->is_string()) {
            raw_type = tmt->as_string();
        }
    }

    if (raw_type == "qwen4_moe" || raw_type == "qwen4_moe_text" || raw_type == "qwen3_5_moe") {
        return ModelArch::Qwen4Moe;
    }
    if (raw_type == "inkling2_loop" || raw_type == "inkling2_loop_text") {
        return ModelArch::Inkling2Mini;
    }

    if (const auto* archs = root.get("architectures"); archs && archs->is_array()) {
        for (const auto& a : archs->as_array()) {
            if (!a.is_string()) continue;
            const std::string& s = a.as_string();
            if (s.find("Qwen4") != std::string::npos) return ModelArch::Qwen4Moe;
            if (s.find("Inkling2") != std::string::npos) return ModelArch::Inkling2Mini;
        }
    }

    err = "unrecognized model_type '" + raw_type + "' in " + model_dir + "/config.json";
    return ModelArch::Unknown;
}

std::string compiled_models_list() {
    std::string s;
#ifdef EXTENSA_MODEL_QWEN4_MOE
    if (!s.empty()) s += ",";
    s += "qwen4_moe";
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
    if (!s.empty()) s += ",";
    s += "inkling2_mini";
#endif
    return s.empty() ? "(none)" : s;
}

void print_usage() {
    const std::string mods = compiled_models_list();
    std::printf(
        "Extensa — Blackwell Multi-Model NVFP4 Inference Engine [models=%s]\n"
        "Usage:\n"
        "  extensa inspect     <model_dir> [--ctx N] [--kv-mode auto|int8|int4]\n"
        "  extensa tokenize    <model_dir> --prompt TEXT [--prompt-file PATH] [--effort xhigh|high|low|off]\n"
        "  extensa load-test   <model_dir> [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4] [--buffered-ple]\n"
        "  extensa generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [--image PATH]...\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]] [--max-tokens N]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--rep-penalty F] [--seed N] [--effort xhigh|high|low|off]\n"
        "                      [--ctx N|auto] [--kv-mode auto|int8|int4] [--vram-headroom MiB] [--ple-cache-mb N] [--buffered-ple] [--raw] [--profile]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N] [--json-object | --json-schema PATH]\n"
        "  extensa dump-logits <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32\n"
        "  extensa skip-eval   <model_dir> --dflash <dflash_dir> (--prompt-file PATH | --prompt-list PATH) --out FILE.jsonl\n"
        "                      [--arms \"off;light;fast;tau=0.05\"] [--temps 0,0.7] [--max-tokens N] [--tf-tokens N] [--tf-file PATH]\n"
        "                      [--rot N] [--ctx N] [--raw] [--effort E]   (EXTENSA_MOE_SKIP evaluation; first arm = reference)\n"
        "                      [--gen-frozen]   (arms det0/det1 = EXTENSA_MOE_DET off/on, chk1/chk2 = EXTENSA_CPU_CHECK 1/2)\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4] [--ple-cache-mb N]\n"
        "  extensa serve       <model_dir> [--lora <lora_dir>] [--lora-scale F] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]]\n"
        "                      [--host 127.0.0.1] [--port 8087] [--model-name ID] [--api-key-file PATH] [--cors-origin ORIGIN] [--idle-sleep SEC]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--ctx N|auto] [--kv-mode auto|int8|int4] [--vram-headroom MiB] [--ple-cache-mb N] [--effort low|high|xhigh|off] [--buffered-ple]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N]\n"
        "\n"
        "  qwen4_moe load-test, generate, dump-logits and serve also take [--expert-store ram|mmap] [--expert-store-path PATH]\n"
        "  (or EXTENSA_EXPERT_STORE / EXTENSA_EXPERT_STORE_PATH; Linux only). mmap is an opt-in fallback for hosts with less\n"
        "  RAM than the 16.9 GiB expert arena: experts are packed once into <model_dir>/.extensa-expert-store.bin (deletable)\n"
        "  and paged from disk instead of swap.\n"
        "  qwen4_moe auto-config (when flags are omitted): serve uses --ctx auto (generate defaults to --ctx 16384): after the\n"
        "  VRAM expert cache is sized, the largest context whose int8 KV fits the hot VRAM KV budget, i.e. 1,024-token pages =\n"
        "  60%% of min(slots, 10240) / 7 slots per page (at least 4) + surplus slots above 10240 / 7, capped at 1048576.\n"
        "  With >= 11264 slots (all 10240 experts in VRAM plus 1024 spare) the host expert arena is released and nothing\n"
        "  is borrowed: surplus slots / 7 only. EXTENSA_VRAM_KV_PAGES=N replaces the budget with N pages.\n"
        "  --kv-mode auto picks int8 unless the requested --ctx does not fit that int8 budget, then int4 with a warning\n"
        "  (int4 KV is lossy: KL 0.10-0.135 vs int8); --kv-mode int8|int4 always wins (int8 past the budget spills KV pages\n"
        "  to host RAM). --ctx auto with --kv-mode int4 fits int4 pages (4 slots each). serve auto-enables\n"
        "  --prefix-cache-disk-mib 2048 when >= 16 GiB disk is free\n"
        "  (pass --prefix-cache-disk-mib 0 or EXTENSA_PREFIX_CACHE_DISK_MIB=0 to disable). Dir defaults to\n"
        "  $XDG_CACHE_HOME/extensa/prefix-cache (v3 content-addressed page-deduped KV store; EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager,\n"
        "  default lazy: RAM-only during active turns, flushing leaf checkpoints >= 2,048 tokens on --idle-sleep, clean shutdown,\n"
        "  or RAM eviction, with LRU eviction, orphan page GC, and a >= 4 GiB free disk space guard).\n",
        mods.c_str());
}

bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] - 'A' + 'a') : a[i];
        const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] - 'A' + 'a') : b[i];
        if (ca != cb) return false;
    }
    return true;
}

bool parse_u32_cli(std::string_view s, uint32_t& out, uint32_t min_v = 0u, uint32_t max_v = UINT32_MAX) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < min_v || v > max_v) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_u64_cli(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_i32_cli(std::string_view s, int32_t& out, int32_t min_v = INT32_MIN, int32_t max_v = INT32_MAX) {
    if (s.empty()) return false;
    int64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < min_v || v > max_v) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_f32_cli(std::string_view s, float& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(tmp.c_str(), &end);
    if (errno == ERANGE || end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool load_api_key_file(const std::string& path, std::vector<std::string>& out_keys, std::string& err) {
    out_keys.clear();
#ifndef _WIN32
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && (st.st_mode & 0077) != 0) {
        std::fprintf(stderr,
                     "[extensa] WARNING: api-key file '%s' has permissions %04o (group/other accessible); "
                     "recommend: chmod 600 %s\n",
                     path.c_str(), static_cast<unsigned>(st.st_mode & 0777), path.c_str());
    }
#endif
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open api-key file: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        std::string key = line.substr(start);
        extensa::server::secure_wipe_string(line);
        if (key.empty() || key[0] == '#') {
            extensa::server::secure_wipe_string(key);
            continue;
        }
        out_keys.push_back(std::move(key));
    }
    if (out_keys.empty()) {
        err = "api-key file is empty: " + path;
        return false;
    }
    return true;
}

bool fast_load_env_enabled() {
    if (const char* env = std::getenv("EXTENSA_FAST_LOAD")) {
        return std::atoi(env) != 0;
    }
    return true;
}

struct AsyncGpuWake {
    std::atomic<bool> done{false};
    bool ok{false};
    extensa::DeviceInfo dev{};
    std::string err;
    std::thread th;

    void start(int device_id = 0) {
        done.store(false, std::memory_order_relaxed);
        ok = false;
        err.clear();
        th = std::thread([this, device_id]() {
            ok = extensa::query_device_info(device_id, dev, err);
            done.store(true, std::memory_order_release);
        });
    }

    bool wait(extensa::DeviceInfo& out_dev, std::string& out_err) {
        if (th.joinable()) th.join();
        if (!ok) {
            out_err = err;
            return false;
        }
        out_dev = dev;
        return extensa::cuda_set_device(dev.device_id, out_err);
    }

    ~AsyncGpuWake() {
        if (th.joinable()) th.join();
    }
};

void prefetch_dflash_async(const std::string& dflash_dir) {
#ifndef _WIN32
    if (dflash_dir.empty()) return;
    const std::string p = dflash_dir + "/model.safetensors";
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
        ::close(fd);
    }
#else
    (void) dflash_dir;
#endif
}

int cmd_tokenize(const std::string& model_dir, const std::string& prompt, const std::string& effort) {
    extensa::tokenizer::TiktokenTokenizer tok;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<extensa::tokenizer::ChatMessage> msgs = {{"user", prompt, ""}};
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = effort;
    const auto ids = tok.encode_chat(msgs, opts);

    std::printf("Loaded %u tokens (%s) in %.1f ms. Encoded %zu tokens:\n",
                tok.vocab_size(),
                tok.chat_format() == extensa::tokenizer::ChatFormat::Inkling2 ? "inkling2" : "qwen4",
                load_ms, ids.size());
    for (int32_t id : ids) {
        const std::string piece = tok.decode_token(id);
        std::printf("%6d  '", id);
        for (unsigned char c : piece) {
            if (c == '\n') std::printf("\\n");
            else if (c == '\r') std::printf("\\r");
            else if (c == '\t') std::printf("\\t");
            else if (c < 0x20 || c >= 0x7F) std::printf("\\x%02x", c);
            else std::putchar(c);
        }
        std::printf("'\n");
    }
    return 0;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE

int cmd_inspect_qwen4(const std::string& model_dir, uint32_t ctx_tokens, bool q4_kv) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    Qwen4Config cfg;
    if (!load_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::string mismatch;
    if (!cfg.matches_a3b_shape(mismatch)) {
        std::fprintf(stderr, "error: shape mismatch: %s\n", mismatch.c_str());
        return 1;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::printf("Model directory: %s\n", model_dir.c_str());
    std::printf("Architecture:    %s (%u layers: %u GDN + %u QSA, H=%u, E=%u top-%u, V=%u)\n",
                cfg.model_type.c_str(), cfg.num_hidden_layers,
                Qwen4A3BShape::kNumGdnLayers, Qwen4A3BShape::kNumQsaLayers,
                cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size);
    std::printf("Safetensors:     %zu shards, %zu tensors, %.2f GiB total\n",
                ar.shards().size(), ar.tensors().size(),
                static_cast<double>(ar.total_tensor_bytes()) / (1024.0 * 1024.0 * 1024.0));
    VisionConfig vcfg;
    std::string verr;
    if (load_vision_config(model_dir, vcfg, verr) && vcfg.has_vision) {
        std::printf("Vision Tower:    ViT depth=%u, H=%u (%u heads), MLP=%u, patch=%ux%ux%u, merge=%u -> %u (on-demand)\n",
                    vcfg.depth, vcfg.hidden_size, vcfg.num_heads, vcfg.intermediate_size,
                    vcfg.temporal_patch_size, vcfg.patch_size, vcfg.patch_size,
                    vcfg.spatial_merge_size, vcfg.out_hidden_size);
    }

    auto plan = compute_memory_plan(cfg, dev, ctx_tokens, /*fp8_dense=*/true, q4_kv);
    print_memory_plan(plan, dev);
    return 0;
}

int cmd_load_test_qwen4(const std::string& model_dir,
                        const std::string& lora_dir,
                        float lora_scale,
                        uint32_t ctx_tokens,
                        bool q4_kv,
                        bool direct_ple,
                        const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;

    const auto t_total0 = std::chrono::steady_clock::now();
    if (fast_load_env_enabled()) {
        AsyncGpuWake gpu_wake;
        gpu_wake.start(0);
        if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        if (!gpu_wake.wait(dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!query_device_info(0, dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    const uint64_t free_before = dev.vram_free_bytes;

    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double total_load_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();

    uint64_t free_after = 0, total_after = 0;
    if (!query_vram_usage(free_after, total_after, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("\n=== Extensa Phase 1 Real-Model Load Verified (wall=%.2fs) ===\n", total_load_sec);
    std::printf("  Dense FP8 VRAM:         %.2f / %.2f GiB used (loaded & quantized in %.2fs)\n",
                gib(w.dense_vram.used()), gib(w.dense_vram.capacity()), w.dense_load_sec);
    if (w.lora_loaded) {
        std::printf("  Merged Dense LoRA:      %s (r=%u, alpha=%.4g, scale=%.4g, merged=%u/%u in %.2fs)\n",
                    w.lora_dir.c_str(), w.lora_rank, static_cast<double>(w.lora_alpha),
                    static_cast<double>(w.lora_effective_scale),
                    w.lora_merged_pairs, w.lora_total_pairs, w.lora_merge_sec);
    }
    std::string pin_desc = "pageable-safe";
    if (w.pinned_experts.is_file_backed()) {
        pin_desc = "file-backed (--expert-store mmap)";
    } else if (w.pinned_experts.is_pinned()) {
        pin_desc = "yes";
    } else if (w.pinned_experts.is_partially_pinned()) {
        char pbuf[64];
        std::snprintf(pbuf, sizeof(pbuf), "partial (%.2f/%.2f GiB, %u slabs)",
                      gib(w.pinned_experts.pinned_bytes()), gib(w.pinned_experts.capacity()),
                      w.pinned_experts.pinned_slab_count());
        pin_desc = pbuf;
    }
    std::printf("  Host NVFP4 Experts:     %.2f GiB (10,240 slots packed in %.2fs, pinned=%s, GPU-mapped=%s)\n",
                gib(w.pinned_experts.capacity()), w.experts_load_sec,
                pin_desc.c_str(),
                w.pinned_experts.dev_base() ? "yes" : "no");
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, bulk-DMA verified)\n",
                w.expert_cache_slots, Qwen4A3BShape::kTotalExperts, gib(w.expert_cache_vram.capacity()));
    std::printf("  Live VRAM free:         %.2f GiB -> %.2f GiB (delta %.2f GiB)\n",
                gib(free_before), gib(free_after),
                gib(free_before > free_after ? free_before - free_after : 0));
    std::printf("  PLE io_uring store:     %zu files, %llu rows (%.2f GiB, O_DIRECT=%s, scale=%.6f)\n",
                w.ple.io.file_count(), static_cast<unsigned long long>(w.ple.total_rows),
                gib(w.ple.total_bytes), w.ple.io.direct_io() ? "ON" : "OFF", w.ple.weight_scale);

    constexpr size_t kIters = 100;
    constexpr size_t kHeads = Qwen4A3BShape::kPleNumHeads;
    uint8_t row_buf[kHeads * Qwen4A3BShape::kPleRowDim];
    uint64_t row_ids[kHeads];
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    const auto t_ple0 = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    for (size_t it = 0; it < kIters; ++it) {
        for (size_t h = 0; h < kHeads; ++h) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            row_ids[h] = (rng * 0x2545F4914F6CDD1Dull) % w.ple.total_rows;
        }
        if (!w.ple.fetch_rows(row_ids, kHeads, row_buf, err)) {
            std::fprintf(stderr, "PLE fetch failed: %s\n", err.c_str());
            return 1;
        }
        checksum += row_buf[0] + row_buf[kHeads * Qwen4A3BShape::kPleRowDim - 1];
    }
    const double ple_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ple0).count() / kIters;
    std::printf("  PLE NVMe benchmark:     %.1f us / token (16 random 128B rows via io_uring, chk=%llu)\n",
                ple_us, static_cast<unsigned long long>(checksum));
    return 0;
}

// Logs what Qwen4Engine::init() decided for --ctx auto / --kv-mode auto (nothing when both were explicit).
void log_auto_fit_qwen4(const extensa::models::qwen4_moe::Qwen4Engine& eng, bool ctx_auto, bool kv_auto) {
    const auto& fit = eng.auto_fit_result();
    const uint32_t fit_ctx = std::min<uint32_t>(fit.fit_pages, extensa::models::qwen4_moe::Qwen4Engine::kMaxKvPages) *
                             extensa::models::qwen4_moe::kernels::QsaKvView::kPageTokens;
    // Where the VRAM KV page budget came from: the expert-slot rule, or the EXTENSA_VRAM_KV_PAGES override.
    char how[192];
    if (fit.vram_kv_pages_override >= 0) {
        std::snprintf(how, sizeof(how), "EXTENSA_VRAM_KV_PAGES=%lld (%u expert slots)",
                      static_cast<long long>(fit.vram_kv_pages_override), fit.expert_cache_slots);
    } else {
        std::snprintf(how, sizeof(how), "%u expert slots, %u slots/page -> %u surplus + %u borrowed",
                      fit.expert_cache_slots, fit.slots_per_page, fit.surplus_pages, fit.borrow_pages);
    }
    if (ctx_auto) {
        std::fprintf(stderr,
                     "[extensa] auto-config: ctx=%u (%s KV fit: %s = %u pages x 1024 tokens, cap 1048576; "
                     "override with --ctx N)\n",
                     eng.max_ctx(), eng.q4_kv() ? "int4" : "int8", how, fit.fit_pages);
        return;
    }
    if (!kv_auto) return;
    if (fit.kv_int4_fallback) {
        char shorter[64] = "";
        if (fit_ctx > 0u) std::snprintf(shorter, sizeof(shorter), " or --ctx %u or less", fit_ctx);
        std::fprintf(stderr,
                     "[extensa] WARNING: auto-config: kv_mode=int4 because ctx=%u (%u pages) does not fit int8 KV in VRAM "
                     "(%s = %u pages = %u tokens). "
                     "int4 KV is LOSSY (measured KL 0.10-0.135 vs int8). To keep int8 pass --kv-mode int8 "
                     "(KV pages past the VRAM budget spill to host RAM, slower)%s.\n",
                     eng.max_ctx(), fit.requested_pages, how, fit.fit_pages, fit_ctx, shorter);
    } else {
        std::fprintf(stderr,
                     "[extensa] auto-config: kv_mode=int8 (ctx=%u = %u pages fits the int8 VRAM KV budget of %u pages: "
                     "%s)\n",
                     eng.max_ctx(), fit.requested_pages, fit.fit_pages, how);
    }
}

int cmd_generate_qwen4(const std::string& model_dir,
                       const std::string& lora_dir,
                       float lora_scale,
                       const std::string& dflash_dir,
                       uint32_t spec_window,
                       bool spec_relaxed_set,
                       float spec_relaxed_tau,
                       float spec_relaxed_entropy,
                       const std::string& expert_profile,
                       const std::string& prompt,
                       const std::vector<int32_t>& pretokenized_ids,
                       const std::vector<std::string>& image_paths,
                       const std::string& effort,
                       uint32_t ctx_tokens,
                       bool ctx_auto,
                       bool q4_kv,
                       bool kv_mode_explicit,
                       uint32_t max_tokens,
                       float temperature,
                       float top_p,
                       int32_t top_k,
                       float rep_penalty,
                       uint64_t seed,
                       bool direct_ple,
                       bool raw_prompt,
                       bool profile,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool json_object_mode,
                       const std::string& json_schema_file,
                       const extensa::ExpertStoreOptions& expert_store,
                       const extensa::DiskPrefixCacheOptions& prefix_cache_opts) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    const bool use_fast_load = fast_load_env_enabled();
    AsyncGpuWake gpu_wake;
    if (use_fast_load) {
        gpu_wake.start(0);
        prefetch_dflash_async(dflash_dir);
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::vector<RgbImage> images;
    images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
        RgbImage im;
        if (!decode_image_file(ip, im, err)) {
            std::fprintf(stderr, "image error (%s): %s\n", ip.c_str(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[extensa] loaded image %s (%ux%u RGB)\n", ip.c_str(), im.width, im.height);
        images.push_back(std::move(im));
    }

    std::vector<int32_t> prompt_ids;
    if (!pretokenized_ids.empty()) {
        prompt_ids = pretokenized_ids;
    } else if (raw_prompt) {
        prompt_ids = tok.encode(prompt, /*allow_special=*/true);
    } else {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = prompt;
        if (!images.empty()) {
            for (size_t i = 0; i < images.size(); ++i) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            }
            if (!prompt.empty()) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Text, prompt});
            }
        }
        std::vector<tokenizer::ChatMessage> msgs;
        msgs.push_back(std::move(um));
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        prompt_ids = tok.encode_chat(msgs, opts);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "error: prompt encoded to 0 tokens\n");
        return 1;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    if (use_fast_load) {
        if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
            std::fprintf(stderr, "load error: %s\n", err.c_str());
            return 1;
        }
        if (!gpu_wake.wait(dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!query_device_info(0, dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    // --ctx auto and --kv-mode auto are decided inside Qwen4Engine::init() once the expert slot count is known; until
    // then the weights see INT8 and the largest context (the load-time memory plan is informational only).
    const bool kv_auto = !kv_mode_explicit;
    if (kv_auto) q4_kv = false;
    w.q4_kv = q4_kv;
    const uint32_t load_ctx = ctx_auto ? Qwen4Engine::kMaxCtxTokens : ctx_tokens;

    DFlash2Drafter drafter;
    if (!dflash_dir.empty()) {
        std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dflash_dir.c_str());
        if (!drafter.load(dflash_dir, err)) {
            std::fprintf(stderr, "dflash2 load error: %s\n", err.c_str());
            return 1;
        }
        drafter.set_shadow_tokenizer(&tok);
        std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (block=%u, layers=%u, loaded in %.2fs)\n",
                     static_cast<double>(drafter.vram_bytes()) / (1024.0 * 1024.0),
                     drafter.block_size(), drafter.config().num_hidden_layers, drafter.load_sec());
    }

    if (ctx_auto) {
        std::fprintf(stderr, "[extensa] loading model from %s (ctx=auto, prompt=%zu tok)...\n",
                     model_dir.c_str(), prompt_ids.size());
    } else {
        std::fprintf(stderr, "[extensa] loading model from %s (ctx=%u, prompt=%zu tok)...\n",
                     model_dir.c_str(), ctx_tokens, prompt_ids.size());
    }
    if (!w.load(model_dir, dev, load_ctx, direct_ple, err, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    Qwen4Engine::AutoFitRequest auto_fit{};
    auto_fit.ctx = ctx_auto;
    auto_fit.kv = kv_auto;
    if (!eng.init(&w, ctx_tokens, err, drafter.is_loaded() ? &drafter : nullptr, vram_headroom_mib, ple_cache_mb, q4_kv,
                  auto_fit)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    log_auto_fit_qwen4(eng, ctx_auto, kv_auto);
    eng.set_spec_window(spec_window);
    if (spec_relaxed_set) {
        eng.set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
    }
    if (prefix_cache_opts.enabled()) {
        const char* bf16_env = std::getenv("EXTENSA_DENSE_BF16");
        const bool dense_bf16 = (bf16_env != nullptr && bf16_env[0] == '1');
        const uint64_t model_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                            dflash_dir, dense_bf16);
        std::string derr;
        if (!eng.configure_disk_prefix_cache(prefix_cache_opts, model_fp, derr)) {
            std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
        }
    }
    const std::string warm_path = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
    uint32_t warm_loaded = 0;
    const auto t_warm0 = std::chrono::steady_clock::now();
    if (!eng.load_warm_profile(warm_path, err, &warm_loaded)) {
        std::fprintf(stderr, "warm profile warning: %s\n", err.c_str());
        err.clear();
    }
    const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
    std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                 w.dense_load_sec, w.experts_load_sec, w.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                 warm_loaded, warm_sec, eng.q4_kv() ? "INT4" : "INT8", w.lora_loaded ? " [LoRA ON]" : "",
                 eng.has_drafter() ? " [DFlash2 ON]" : "");

    // Batched prefill prompt tokens (with on-demand GPU vision encoding when --image is given)
    eng.reset_stats();
    eng.set_profile(profile);
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t prefill_tok_count = prompt_ids.size();
    uint32_t prefill_cached_toks = 0;
    if (!images.empty()) {
        std::vector<int32_t> expanded_ids;
        if (!eng.prefill_multimodal_cached(prompt_ids, images, expanded_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "multimodal prefill error: %s\n", err.c_str());
            return 1;
        }
        prefill_tok_count = expanded_ids.size();
    } else if (eng.disk_prefix_cache_enabled()) {
        if (!eng.prefill_cached(prompt_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!eng.forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const auto pf_stats = eng.stats();
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%",
                 prefill_tok_count, pf_sec, prefill_tok_count / std::max(pf_sec, 1e-6),
                 100.0 * pf_stats.expert_cache_hits /
                     std::max<uint64_t>(1, pf_stats.expert_cache_hits + pf_stats.expert_cache_misses));
    if (prefill_cached_toks > 0) {
        std::fprintf(stderr, ", prefix_cached=%u", prefill_cached_toks);
    }
    std::fprintf(stderr, ")\n");

    eng.reset_stats();
    eng.set_profile(profile);
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.repetition_penalty = rep_penalty;
    sp.seed = seed;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);

    std::unique_ptr<server::JsonGrammarRunner> grammar_runner;
    if (json_object_mode || !json_schema_file.empty()) {
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "cannot open --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const auto parsed = json::parse(txt);
            if (!parsed.ok || !parsed.value.is_object()) {
                std::fprintf(stderr, "invalid JSON in --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            server::JsonSchemaGrammar gram;
            if (!server::JsonSchemaGrammar::from_json_schema(parsed.value, gram, err)) {
                std::fprintf(stderr, "invalid JSON schema: %s\n", err.c_str());
                return 1;
            }
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                std::move(gram), &tok, Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else {
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                server::JsonSchemaGrammar::make_json_object(), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        }
        const int32_t think_start_id = tok.special_id("<think>");
        const int32_t think_end_id = tok.special_id("</think>");
        if (!raw_prompt && effort != "off" && think_start_id >= 0 && think_end_id >= 0) {
            grammar_runner->set_activate_after(think_end_id);
        }
    }

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner) (void) grammar_runner->accept_token(tid);
        const std::string piece = tok.decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (max_tokens > 0) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
            return 1;
        }
        if (cur_tok != Qwen4A3BShape::kEosTokenId && cur_tok != Qwen4A3BShape::kEotTokenId) {
            emit_tok(cur_tok);
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens) {
                if (eng.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!eng.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nspeculative decode error: %s\n", err.c_str());
                        return 1;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == Qwen4A3BShape::kEosTokenId || t == Qwen4A3BShape::kEotTokenId) {
                            hit_eos = true;
                            break;
                        }
                        emit_tok(t);
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!eng.forward_token(cur_tok, /*compute_logits=*/true, err)) {
                        std::fprintf(stderr, "\ndecode error: %s\n", err.c_str());
                        return 1;
                    }
                    if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
                        return 1;
                    }
                    if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
                        break;
                    }
                    emit_tok(cur_tok);
                }
            }
        }
    }
    std::printf("\n");
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const auto ds = eng.stats();
    const double hit_pct = 100.0 * ds.expert_cache_hits /
                           std::max<uint64_t>(1, ds.expert_cache_hits + ds.expert_cache_misses);
    std::fprintf(stderr,
                 "[extensa] decode: %zu tok in %.2fs (%.2f tok/s | cache hit %.1f%% | ple_io %.1fms | miss_cpu %.1fms)",
                 generated.size(), dec_sec, generated.size() / std::max(dec_sec, 1e-6),
                 hit_pct, ds.ple_io_ms, ds.miss_h2d_ms);
    if (ds.spec_rounds > 0) {
        const double mean_tok = 1.0 + static_cast<double>(ds.spec_accepted) / static_cast<double>(ds.spec_rounds);
        const double acc_pct = 100.0 * ds.spec_accepted / std::max<uint64_t>(1, ds.spec_drafted);
        std::fprintf(stderr, " | dflash2=%.2f tok/round (accept %.1f%%, %llu rounds",
                     mean_tok, acc_pct, static_cast<unsigned long long>(ds.spec_rounds));
        if (ds.spec_branch_b_wins > 0) {
            std::fprintf(stderr, ", branch_b=%llu", static_cast<unsigned long long>(ds.spec_branch_b_wins));
        }
        if (ds.grammar_forced_tokens > 0) {
            std::fprintf(stderr, ", gram_forced=%llu", static_cast<unsigned long long>(ds.grammar_forced_tokens));
        }
        std::fprintf(stderr, ")");
    }
    std::fprintf(stderr, "\n");
    if (ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        std::fprintf(stderr, "[extensa] moe: cpu experts/round %.1f, skipped experts/round %.1f, substitute pairs/round %.1f (%s)\n",
                     ds.decode_cpu_experts / nr, ds.skip_dropped_experts / nr, ds.skip_subst_pairs / nr,
                     extensa::models::qwen4_moe::moe_skip_describe(eng.moe_skip()).c_str());
        uint64_t lgl = 0, lgu = 0, lgi = 0, lgn = 0;
        eng.layer_graph_stats(lgl, lgu, lgi, lgn);
        if (lgl > 0) {
            std::fprintf(stderr, "[extensa] layer graphs: %llu launches (%.1f nodes each), %llu updated, %llu instantiated\n",
                         static_cast<unsigned long long>(lgl), static_cast<double>(lgn) / static_cast<double>(lgl),
                         static_cast<unsigned long long>(lgu), static_cast<unsigned long long>(lgi));
            using QE = extensa::models::qwen4_moe::Qwen4Engine;
            const uint32_t seg[5][2] = {{0u, 2u}, {2u, 40u}, {QE::kLgSlotLmHead, QE::kLgSlotLmHead + 1u},
                                        {QE::kLgSlotTail, QE::kLgSlotTail + 1u}, {QE::kLgSlotCommit, QE::kLgSlotCommit + 1u}};
            const char* nm[5] = {"layers 0-1", "layers 2-39", "lm_head", "moe tail", "commit"};
            for (int i = 0; i < 5; ++i) {
                uint64_t a = 0, b = 0, c = 0;
                eng.layer_graph_slot_stats(seg[i][0], seg[i][1], a, b, c);
                if (a > 0)
                    std::fprintf(stderr, "[extensa]   graphs %s: %llu launches (%.1f nodes each, %.2f per round), %llu instantiated\n",
                                 nm[i], static_cast<unsigned long long>(a), static_cast<double>(c) / static_cast<double>(a),
                                 static_cast<double>(a) / nr, static_cast<unsigned long long>(b));
            }
        }
    }
    if (profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2 ms/round] draft=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f\n"
                     "[verify  ms/round] hc=%.2f gdn=%.2f qsa=%.2f moe_all=%.2f lm_head=%.2f ple_gpu=%.2f miss_cpu=%.2f decode_hit=%.1f%% pcie_split=%.1f/r inplace=%.1f/r\n",
                     ds.prof_dflash_draft_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.prof_hc_ms / nr, ds.prof_gdn_ms / nr, ds.prof_qsa_ms / nr,
                     ds.prof_moe_gpu_ms / nr, ds.prof_lm_head_ms / nr, ds.prof_ple_gpu_ms / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct,
                     static_cast<double>(ds.decode_pcie_split_experts) / nr,
                     static_cast<double>(ds.decode_pcie_inplace_promos) / nr);
        double join_bubble = 0.0, join_excess = 0.0, join_arm = 0.0, join_mcompute = 0.0;
        uint64_t join_uhits = 0, join_umiss = 0;
        for (const auto& lj : ds.layer_join) {
            join_bubble += lj.cpu_bubble_ms;
            join_excess += lj.gpu_excess_ms;
            join_arm += lj.cpu_arm_ms;
            join_mcompute += lj.cpu_compute_ms;
            join_uhits += lj.unique_hits;
            join_umiss += lj.unique_misses;
        }
        std::fprintf(stderr,
                     "[joins  ms/round] cpu_bubble=%.2f gpu_excess=%.2f cpu_arm=%.2f cpu_miss=%.2f | unique hits/round=%.1f misses/round=%.1f\n",
                     join_bubble / nr, join_excess / nr, join_arm / nr, join_mcompute / nr,
                     static_cast<double>(join_uhits) / nr, static_cast<double>(join_umiss) / nr);
    } else if (profile && ds.tokens_processed > 0) {
        const double nt = static_cast<double>(ds.tokens_processed);
        std::fprintf(stderr,
                     "[profile ms/tok] hc=%.2f gdn=%.2f qsa=%.2f rtr+sh=%.2f miss_dma=%.2f moe_gpu=%.2f lm_head=%.2f ple_gpu=%.2f ple_io=%.2f\n",
                     ds.prof_hc_ms / nt, ds.prof_gdn_ms / nt, ds.prof_qsa_ms / nt,
                     ds.prof_router_shared_ms / nt, ds.prof_miss_dma_ms / nt,
                     ds.prof_moe_gpu_ms / nt, ds.prof_lm_head_ms / nt,
                     ds.prof_ple_gpu_ms / nt, ds.ple_io_ms / nt);
    }
    if (eng.disk_prefix_cache_enabled()) {
        std::string ferr;
        if (!eng.flush_disk_prefix_cache(ferr)) {
            std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", ferr.c_str());
        }
    }
    if (!warm_path.empty()) {
        std::string serr;
        (void) eng.save_warm_profile(warm_path, serr);
    }
    return 0;
}

int cmd_dump_logits_qwen4(const std::string& model_dir,
                          const std::string& lora_dir,
                          float lora_scale,
                          const std::string& prompt,
                          const std::vector<int32_t>& pretokenized_ids,
                          const std::string& out_path,
                          uint32_t ctx_tokens,
                          bool q4_kv,
                          bool direct_ple,
                          uint32_t ple_cache_mb,
                          const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids = !pretokenized_ids.empty() ? pretokenized_ids : tok.encode(prompt, /*allow_special=*/true);
    if (ids.empty()) {
        std::fprintf(stderr, "error: 0 tokens\n");
        return 1;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, nullptr, 64, ple_cache_mb, q4_kv)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    std::vector<float> row;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!eng.forward_token(ids[i], /*compute_logits=*/true, err)) {
            std::fprintf(stderr, "forward_token error at %zu: %s\n", i, err.c_str());
            return 1;
        }
        if (!eng.copy_logits_to_host(row, err)) {
            std::fprintf(stderr, "copy_logits error: %s\n", err.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each) to %s (slots=%u)\n",
                 ids.size(), row.size(), out_path.c_str(), w.expert_cache_slots);
    return 0;
}

// skip-eval (evaluation tool for EXTENSA_MOE_SKIP, qwen4_moe + DFlash2): per prompt, one prefill, then every arm
// (MoE skip policy) from the same fork point (recurrent state + expert residency restored, see Qwen4Engine::fork_save):
//  gen: DFlash2 generation of --max-tokens at each --temps value (arm order rotated per prompt/temperature), reporting
//       tok/s, rounds, CPU experts / round, skipped experts / round;
//  tf:  teacher forcing of --tf-tokens tokens (the first arm's greedy output, or --tf-file text) through the verify
//       path in chunks of 8, reporting per-position KL(first arm || arm), top-1 agreement and NLL of the forced tokens.
// Prompts: --prompt / --prompt-file, or --prompt-list FILE (prompts separated by a line "=====PROMPT=====").
// Output: JSON lines to --out.
struct SkipEvalOpts {
    std::vector<std::string> arms{"off"};
    std::vector<float> temps{0.0f};
    uint32_t tf_tokens{0};
    std::string tf_file;
    std::string prompt_list;
    uint32_t rot{0};
    bool no_gen{false};
    bool reprefill{false};  // diagnostic: re-prefill instead of fork_restore before each tf arm
    bool tf_live{false};    // tf with live expert promotions (default: residency frozen at the fork point)
    bool gen_frozen{false}; // gen with residency frozen at the fork point (diagnostic; default: live promotions)
    uint32_t gen_arms{0};   // gen only the first N arms (0 = all)
    bool warmup{false};     // one discarded gen of the first arm before each temperature's arms
};

std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

std::vector<std::string> split_str(const std::string& s, char d) {
    std::vector<std::string> out;
    size_t p = 0;
    while (p <= s.size()) {
        size_t e = s.find(d, p);
        if (e == std::string::npos) e = s.size();
        if (e > p) out.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return out;
}

int cmd_skip_eval_qwen4(const std::string& model_dir, const std::string& dflash_dir, const std::string& expert_profile,
                        const std::string& prompt, bool raw_prompt, const std::string& effort, uint32_t ctx_tokens,
                        bool q4_kv, bool direct_ple, uint64_t vram_headroom_mib, uint32_t ple_cache_mb,
                        uint32_t max_tokens, float top_p, int32_t top_k, uint64_t seed,
                        const extensa::ExpertStoreOptions& expert_store, const std::string& out_path,
                        const SkipEvalOpts& o) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;
    std::string err;
    if (dflash_dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "skip-eval requires --dflash and --out\n");
        return 2;
    }
    std::vector<MoeSkipPolicy> pol;
    std::vector<uint32_t> chk_mode;  // arms "chk1" / "chk2": policy off with EXTENSA_CPU_CHECK mode 1 / 2 for that arm
    std::vector<int> det_mode;       // arms "det0" / "det1": policy off with EXTENSA_MOE_DET off / on for that arm
    // arms "lg0" / "lg1" and "zc0" / "zc1", alone or joined by '+' (e.g. "lg1+zc0"): policy off with
    // EXTENSA_LAYER_GRAPH / EXTENSA_Q8_ZC off / on for that arm
    std::vector<int> lg_mode;
    std::vector<int> zc_mode;
    std::vector<int> lm_mode;  // "lm0" / "lm1": EXTENSA_LMHEAD_GRAPH off / on
    std::vector<int> tg_mode;  // "tg0" / "tg1": EXTENSA_TAIL_GRAPH off / on
    std::vector<int> lf_mode;  // "lf0" / "lf1" / "lf2": EXTENSA_LAYER_GRAPH_FROM for that arm
    std::vector<int> cg_mode;  // "cg0" / "cg1": EXTENSA_COMMIT_GRAPH off / on
    for (const auto& a : o.arms) {
        MoeSkipPolicy p;
        chk_mode.push_back(a == "chk1" ? 1u : (a == "chk2" ? 2u : 0u));
        det_mode.push_back(a == "det0" ? 0 : (a == "det1" ? 1 : -1));
        int lgm = -1, zcm = -1, lmm = -1, tgm = -1, lfm = -1, cgm = -1;
        {
            bool all_known = !a.empty();
            size_t b = 0;
            while (all_known && b <= a.size()) {
                const size_t e = std::min(a.find('+', b), a.size());
                const std::string t = a.substr(b, e - b);
                if (t == "lg0" || t == "lg1") lgm = t[2] - '0';
                else if (t == "zc0" || t == "zc1") zcm = t[2] - '0';
                else if (t == "lm0" || t == "lm1") lmm = t[2] - '0';
                else if (t == "tg0" || t == "tg1") tgm = t[2] - '0';
                else if (t == "lf0" || t == "lf1" || t == "lf2") lfm = t[2] - '0';
                else if (t == "cg0" || t == "cg1") cgm = t[2] - '0';
                else all_known = false;
                b = e + 1;
            }
            if (!all_known) lgm = zcm = lmm = tgm = lfm = cgm = -1;
        }
        lg_mode.push_back(lgm);
        zc_mode.push_back(zcm);
        lm_mode.push_back(lmm);
        tg_mode.push_back(tgm);
        lf_mode.push_back(lfm);
        cg_mode.push_back(cgm);
        if (chk_mode.back() != 0u || det_mode.back() >= 0 || lg_mode.back() >= 0 || zc_mode.back() >= 0 ||
            lm_mode.back() >= 0 || tg_mode.back() >= 0 || lf_mode.back() >= 0 ||
            cg_mode.back() >= 0) {
            pol.push_back(p);
            continue;
        }
        if (!parse_moe_skip(a.c_str(), p, &err)) {
            std::fprintf(stderr, "bad arm '%s': %s\n", a.c_str(), err.c_str());
            return 2;
        }
        pol.push_back(p);
    }
    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::string> prompts;
    if (!o.prompt_list.empty()) {
        std::ifstream ifs(o.prompt_list, std::ios::binary);
        const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const std::string sep = "=====PROMPT=====";
        size_t p = 0;
        while (p < txt.size()) {
            size_t e = txt.find(sep, p);
            if (e == std::string::npos) e = txt.size();
            std::string one = txt.substr(p, e - p);
            while (!one.empty() && (one.front() == '\n' || one.front() == '\r')) one.erase(one.begin());
            while (!one.empty() && (one.back() == '\n' || one.back() == '\r')) one.pop_back();
            if (!one.empty()) prompts.push_back(one);
            p = e + sep.size();
        }
    } else {
        prompts.push_back(prompt);
    }
    std::vector<int32_t> tf_text_ids;
    if (!o.tf_file.empty()) {
        std::ifstream ifs(o.tf_file, std::ios::binary);
        const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        tf_text_ids = tok.encode(txt, /*allow_special=*/false);
        if (tf_text_ids.size() > o.tf_tokens) tf_text_ids.resize(o.tf_tokens);
    }
    auto encode = [&](const std::string& text) {
        if (raw_prompt) return tok.encode(text, /*allow_special=*/true);
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = text;
        std::vector<tokenizer::ChatMessage> msgs;
        msgs.push_back(std::move(um));
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        return tok.encode_chat(msgs, opts);
    };
    size_t max_prompt = 0;
    std::vector<std::vector<int32_t>> pids;
    std::vector<std::vector<int32_t>> tf_per_prompt;  // prompt-list entries may carry their own tf text after =====TF=====
    for (const auto& p0 : prompts) {
        std::string p = p0;
        std::vector<int32_t> tfp;
        const size_t cut = p.find("=====TF=====");
        if (cut != std::string::npos) {
            std::string t = p.substr(cut + 12);
            while (!t.empty() && (t.front() == '\n' || t.front() == '\r')) t.erase(t.begin());
            tfp = tok.encode(t, /*allow_special=*/false);
            if (tfp.size() > o.tf_tokens) tfp.resize(o.tf_tokens);
            p = p.substr(0, cut);
            while (!p.empty() && (p.back() == '\n' || p.back() == '\r')) p.pop_back();
        }
        pids.push_back(encode(p));
        tf_per_prompt.push_back(std::move(tfp));
        max_prompt = std::max(max_prompt, pids.back().size());
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    DFlash2Drafter drafter;
    if (!drafter.load(dflash_dir, err)) {
        std::fprintf(stderr, "dflash2 load error: %s\n", err.c_str());
        return 1;
    }
    drafter.set_shadow_tokenizer(&tok);
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err, 0ull, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, &drafter, vram_headroom_mib, ple_cache_mb, q4_kv)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    if (!expert_profile.empty()) {
        uint32_t wl = 0;
        if (!eng.load_warm_profile(expert_profile, err, &wl)) err.clear();
    }
    FILE* out = std::fopen(out_path.c_str(), "ab");
    if (out == nullptr) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    const MoeSkipPolicy env_policy = eng.moe_skip();
    const bool env_det = eng.moe_det();
    std::fprintf(stderr, "[skip-eval] %zu prompt(s), %zu arm(s), slots=%u, ctx=%u\n", prompts.size(), pol.size(),
                 w.expert_cache_slots, ctx_tokens);
    const size_t V = S::kVocabSize;

    for (size_t pi = 0; pi < pids.size(); ++pi) {
        const auto& ids = pids[pi];
        if (pi > 0 && !eng.reset(err)) {
            std::fprintf(stderr, "reset error: %s\n", err.c_str());
            return 1;
        }
        const uint32_t need = static_cast<uint32_t>(ids.size()) + std::max(max_tokens, o.tf_tokens) + 64u;
        if (need > eng.max_ctx()) {
            std::fprintf(stderr, "prompt %zu: %zu tokens + generation exceed ctx %u\n", pi, ids.size(), eng.max_ctx());
            return 1;
        }
        if (!eng.set_moe_skip(MoeSkipPolicy{}, err)) return 1;
        eng.reset_stats();
        const auto t_pf0 = Clock::now();
        if (!eng.forward_batch(ids.data(), static_cast<uint32_t>(ids.size()), /*compute_last_logits=*/true, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
        const double pf_sec = std::chrono::duration<double>(Clock::now() - t_pf0).count();
        std::vector<float> l0;
        if (!eng.copy_logits_to_host(l0, err)) return 1;
        // First token per temperature from the shared prefill logits.
        std::vector<int32_t> first(o.temps.size(), -1);
        for (size_t ti = 0; ti < o.temps.size(); ++ti) {
            SamplingParams sp;
            sp.temperature = o.temps[ti];
            sp.top_p = top_p;
            sp.top_k = top_k;
            sp.seed = seed + pi;
            std::vector<int32_t> none;
            if (!eng.sample_next(sp, none, first[ti], err)) return 1;
        }
        if (!eng.ensure_kv_pages(need, err)) {
            std::fprintf(stderr, "ensure_kv_pages error: %s\n", err.c_str());
            return 1;
        }
        if (!eng.fork_save(err)) {
            std::fprintf(stderr, "fork_save error: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[skip-eval] prompt %zu: %zu tok, prefill %.1fs (%.1f tok/s)\n", pi, ids.size(), pf_sec,
                     ids.size() / std::max(pf_sec, 1e-6));
        std::fprintf(out, "{\"phase\":\"prefill\",\"prompt\":%zu,\"tokens\":%zu,\"sec\":%.3f}\n", pi, ids.size(), pf_sec);
        std::fflush(out);

        std::vector<int32_t> exact_greedy;
        // ---- gen ----
        for (size_t ti = 0; ti < o.temps.size() && max_tokens > 0 && !o.no_gen; ++ti) {
            const size_t n_gen = (o.gen_arms > 0u) ? std::min<size_t>(o.gen_arms, pol.size()) : pol.size();
            for (size_t j = (o.warmup ? 0u : 1u); j <= n_gen; ++j) {
                const bool warm = (j == 0u);
                const size_t ai = warm ? 0u : (o.gen_arms > 0u ? (j - 1u) : ((j - 1u + o.rot + pi + ti) % pol.size()));
                uint32_t reloaded = 0;
                if (!eng.fork_restore(err, &reloaded)) {
                    std::fprintf(stderr, "fork_restore error: %s\n", err.c_str());
                    return 1;
                }
                if (!eng.set_moe_skip(pol[ai], err)) return 1;
                eng.set_moe_det(det_mode[ai] >= 0 ? (det_mode[ai] == 1) : env_det);
                eng.set_layer_graph_override(lg_mode[ai]);
                eng.set_q8_zc_override(zc_mode[ai]);
                eng.set_lmhead_graph_override(lm_mode[ai]);
                eng.set_tail_graph_override(tg_mode[ai]);
                eng.set_layer_graph_from_override(lf_mode[ai]);
                eng.set_commit_graph_override(cg_mode[ai]);
                eng.set_freeze_residency(o.gen_frozen);
                eng.reset_stats();
                SamplingParams sp;
                sp.temperature = o.temps[ti];
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed + pi;
                std::vector<int32_t> gen;
                std::vector<int32_t> step;
                int32_t cur = first[ti];
                bool eos = (cur == S::kEosTokenId || cur == S::kEotTokenId);
                const auto t0 = Clock::now();
                if (!eos) gen.push_back(cur);
                while (!eos && gen.size() < max_tokens) {
                    if (!eng.speculative_step(cur, max_tokens - static_cast<uint32_t>(gen.size()), sp, gen, step, err)) {
                        std::fprintf(stderr, "speculative error: %s\n", err.c_str());
                        return 1;
                    }
                    for (int32_t t : step) {
                        if (t == S::kEosTokenId || t == S::kEotTokenId) {
                            eos = true;
                            break;
                        }
                        gen.push_back(t);
                        cur = t;
                        if (gen.size() >= max_tokens) break;
                    }
                    if (step.empty()) break;
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                eng.set_freeze_residency(false);
                const auto ds = eng.stats();
                const double nr = std::max<double>(1.0, static_cast<double>(ds.spec_rounds));
                const double hit = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
                std::string text;
                for (int32_t t : gen) text += tok.decode_token(t);
                if (warm) {
                    std::fprintf(stderr, "[skip-eval] p%zu T%.1f warmup %zu tok %.2f tok/s\n", pi, o.temps[ti], gen.size(),
                                 gen.size() / std::max(sec, 1e-6));
                    continue;
                }
                if (o.temps[ti] == 0.0f && ai == 0) exact_greedy = gen;
                std::fprintf(out,
                             "{\"phase\":\"gen\",\"prompt\":%zu,\"arm\":\"%s\",\"arm_i\":%zu,\"slot\":%zu,\"temp\":%.2f,"
                             "\"n\":%zu,\"sec\":%.4f,\"tps\":%.3f,\"rounds\":%llu,\"ms_round\":%.3f,\"tok_round\":%.4f,"
                             "\"cpu_round\":%.3f,\"drop_round\":%.3f,\"dpair_round\":%.3f,\"sub_round\":%.3f,"
                             "\"hit\":%.2f,\"reloaded\":%u,\"eos\":%d,\"text\":\"%s\"}\n",
                             pi, json_esc(o.arms[ai]).c_str(), ai, j - 1u, o.temps[ti], gen.size(), sec,
                             gen.size() / std::max(sec, 1e-6), static_cast<unsigned long long>(ds.spec_rounds),
                             1000.0 * sec / nr, gen.size() / nr, ds.decode_cpu_experts / nr,
                             ds.skip_dropped_experts / nr, ds.skip_dropped_pairs / nr, ds.skip_subst_pairs / nr, hit,
                             reloaded, eos ? 1 : 0, json_esc(text).c_str());
                std::fflush(out);
                std::fprintf(stderr, "[skip-eval] p%zu T%.1f %-24s %4zu tok %6.2f tok/s %5.1f ms/r cpu/r %6.1f drop/r %5.1f hit %.1f%%\n",
                             pi, o.temps[ti], o.arms[ai].c_str(), gen.size(), gen.size() / std::max(sec, 1e-6),
                             1000.0 * sec / nr, ds.decode_cpu_experts / nr, ds.skip_dropped_experts / nr, hit);
            }
        }
        // ---- tf ----
        std::vector<int32_t> X;
        if (o.tf_tokens > 0) {
            if (!tf_per_prompt[pi].empty()) {
                X = tf_per_prompt[pi];
            } else if (!tf_text_ids.empty()) {
                X = tf_text_ids;
            } else {
                X = exact_greedy;
                if (X.empty()) {
                    // no greedy gen with arm 0: generate the reference greedily now
                    X.push_back(first[0]);
                }
            }
            if (X.size() > o.tf_tokens) X.resize(o.tf_tokens);
        }
        if (X.size() >= 2) {
            const uint32_t M = static_cast<uint32_t>(X.size());
            std::vector<float> ref_lp;  // reference log-probs, (M-1) x V ... positions 0..M-2 predict X[1..M-1]
            std::vector<int32_t> ref_arg(M, -1);
            std::vector<float> rows;
            std::vector<double> lse(M);
            std::vector<size_t> order;
            for (size_t j = 0; j < pol.size(); ++j) order.push_back(j);
            order.push_back(0);  // exact repeat of arm 0 (floor)
            for (size_t oi = 0; oi < order.size(); ++oi) {
                const size_t ai = order[oi];
                if (o.reprefill) {
                    if (!eng.reset(err) || !eng.set_moe_skip(MoeSkipPolicy{}, err) ||
                        !eng.forward_batch(ids.data(), static_cast<uint32_t>(ids.size()), true, err) ||
                        !eng.ensure_kv_pages(need, err)) {
                        std::fprintf(stderr, "reprefill error: %s\n", err.c_str());
                        return 1;
                    }
                } else if (!eng.fork_restore(err)) {
                    return 1;
                }
                if (!eng.set_moe_skip(pol[ai], err)) return 1;
                eng.set_cpu_check_mode(chk_mode[ai]);
                eng.set_moe_det(det_mode[ai] >= 0 ? (det_mode[ai] == 1) : env_det);
                eng.set_layer_graph_override(lg_mode[ai]);
                eng.set_q8_zc_override(zc_mode[ai]);
                eng.set_lmhead_graph_override(lm_mode[ai]);
                eng.set_tail_graph_override(tg_mode[ai]);
                eng.set_layer_graph_from_override(lf_mode[ai]);
                eng.set_commit_graph_override(cg_mode[ai]);
                eng.set_freeze_residency(!o.tf_live);
                {
                    char mk[96];
                    std::snprintf(mk, sizeof(mk), "tf p%zu arm %zu oi %zu", pi, ai, oi);
                    det_trace_mark(mk);
                }
                eng.reset_stats();
                std::vector<double> kl;
                std::vector<double> nll;
                uint32_t agree = 0, npos = 0, agree_x = 0;
                std::vector<float> cur_lp;
                uint64_t lhash = 1469598103934665603ull;
                double vsec = 0.0;  // verify_forward_rows time only (excludes the host KL work)
                const auto t0 = Clock::now();
                for (uint32_t off = 0; off < M; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, M - off);
                    if (b < 2u && off > 0u) break;  // the verify path needs >= 2 rows
                    const auto tv0 = Clock::now();
                    if (!eng.verify_forward_rows(X.data() + off, b, err)) {
                        std::fprintf(stderr, "tf forward error: %s\n", err.c_str());
                        return 1;
                    }
                    vsec += std::chrono::duration<double>(Clock::now() - tv0).count();
                    if (!eng.copy_logits_rows_to_host(rows, b, err)) return 1;
                    for (size_t q = 0; q < static_cast<size_t>(b) * V; ++q) {  // FNV-1a over the logit bits
                        uint32_t bits;
                        std::memcpy(&bits, rows.data() + q, 4);
                        lhash = (lhash ^ bits) * 1099511628211ull;
                    }
                    for (uint32_t r = 0; r < b; ++r) {
                        const uint32_t i = off + r;  // logits after X[i] predict X[i+1]
                        if (i + 1u >= M) break;
                        const float* lg = rows.data() + static_cast<size_t>(r) * V;
                        double mx = -1e300;
                        int32_t am = 0;
                        for (size_t v = 0; v < V; ++v) {
                            if (lg[v] > mx) {
                                mx = lg[v];
                                am = static_cast<int32_t>(v);
                            }
                        }
                        double z = 0.0;
                        for (size_t v = 0; v < V; ++v) z += std::exp(static_cast<double>(lg[v]) - mx);
                        const double l = mx + std::log(z);
                        nll.push_back(l - lg[X[i + 1u]]);
                        if (am == X[i + 1u]) ++agree_x;
                        if (oi == 0) {
                            ref_lp.resize(static_cast<size_t>(M) * V);
                            float* dst = ref_lp.data() + static_cast<size_t>(i) * V;
                            for (size_t v = 0; v < V; ++v) dst[v] = static_cast<float>(lg[v] - l);
                            ref_arg[i] = am;
                            kl.push_back(0.0);
                            ++agree;
                        } else {
                            const float* rp = ref_lp.data() + static_cast<size_t>(i) * V;
                            double k = 0.0;
                            for (size_t v = 0; v < V; ++v) {
                                const double pr = std::exp(static_cast<double>(rp[v]));
                                if (pr > 0.0) k += pr * (rp[v] - (lg[v] - l));
                            }
                            kl.push_back(std::max(0.0, k));
                            if (am == ref_arg[i]) ++agree;
                        }
                        ++npos;
                    }
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                eng.set_freeze_residency(false);
                eng.set_cpu_check_mode(0u);
                const auto ds = eng.stats();
                std::string kls, nlls;
                for (size_t q = 0; q < kl.size(); ++q) {
                    char b[32];
                    std::snprintf(b, sizeof(b), "%s%.6g", q ? "," : "", kl[q]);
                    kls += b;
                    std::snprintf(b, sizeof(b), "%s%.5g", q ? "," : "", nll[q]);
                    nlls += b;
                }
                const double calls = std::max<double>(1.0, (M + 7u) / 8u);
                std::fprintf(out,
                             "{\"phase\":\"tf\",\"prompt\":%zu,\"arm\":\"%s\",\"arm_i\":%zu,\"rep\":%d,\"src\":\"%s\","
                             "\"lhash\":\"%016llx\",\"vsec\":%.4f,\"npos\":%u,\"agree\":%u,\"agree_x\":%u,\"sec\":%.3f,\"cpu_call\":%.3f,\"drop_call\":%.3f,\"kl\":[%s],"
                             "\"nll\":[%s]}\n",
                             pi, json_esc(o.arms[ai]).c_str(), ai, (oi + 1 == order.size()) ? 1 : 0,
                             (tf_text_ids.empty() && tf_per_prompt[pi].empty()) ? "greedy" : "text", static_cast<unsigned long long>(lhash), vsec, npos, agree, agree_x, sec, ds.decode_cpu_experts / calls,
                             ds.skip_dropped_experts / calls, kls.c_str(), nlls.c_str());
                std::fflush(out);
                double mkl = 0.0;
                for (double k : kl) mkl += k;
                std::fprintf(stderr, "[skip-eval] p%zu tf %-24s%s npos %u argmax=x %u top1 %.4f meanKL %.5f cpu/call %.1f drop/call %.1f\n",
                             pi, o.arms[ai].c_str(), (oi + 1 == order.size()) ? " (rep)" : "", npos, agree_x,
                             agree / std::max(1.0, static_cast<double>(npos)), mkl / std::max<size_t>(1, kl.size()),
                             ds.decode_cpu_experts / calls, ds.skip_dropped_experts / calls);
                {
                    uint64_t lgl = 0, lgu = 0, lgi = 0, lgn = 0;
                    eng.layer_graph_stats(lgl, lgu, lgi, lgn);
                    std::fprintf(stderr, "[skip-eval]   layer graphs so far: %llu launches, %llu instantiated\n",
                                 static_cast<unsigned long long>(lgl), static_cast<unsigned long long>(lgi));
                }
            }
        }
    }
    std::fclose(out);
    (void) eng.set_moe_skip(env_policy, err);
    return 0;
}

int cmd_serve_qwen4(const std::string& model_dir,
                    const std::string& lora_dir,
                    float lora_scale,
                    const std::string& dflash_dir,
                    uint32_t spec_window,
                    bool spec_relaxed_set,
                    float spec_relaxed_tau,
                    float spec_relaxed_entropy,
                    const std::string& expert_profile,
                    const std::string& host,
                    uint16_t port,
                    const std::string& model_name,
                    const std::string& api_key_file,
                    const std::string& cors_origin,
                    uint32_t idle_sleep_sec,
                    float default_temp,
                    float default_top_p,
                    int32_t default_top_k,
                    const std::string& effort,
                    uint32_t ctx_tokens,
                    bool ctx_auto,
                    bool q4_kv,
                    bool kv_mode_explicit,
                    bool direct_ple,
                    uint64_t vram_headroom_mib,
                    uint32_t ple_cache_mb,
                    const extensa::ExpertStoreOptions& expert_store,
                    extensa::DiskPrefixCacheOptions prefix_cache_opts,
                    bool prefix_cache_explicit) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    if (!prefix_cache_explicit) {
        const std::string target_dir =
            !prefix_cache_opts.dir.empty() ? prefix_cache_opts.dir : default_prefix_cache_dir();
        uint64_t avail_bytes = 0;
        if (!target_dir.empty() && query_free_disk_bytes_for_path(target_dir, avail_bytes)) {
            const auto disk_sel = auto_select_prefix_cache_disk_mib(
                /*disk_mib_explicit=*/false, /*explicit_disk_mib=*/0ull, /*is_serve_cmd=*/true, avail_bytes);
            if (disk_sel.auto_selected && disk_sel.disk_budget_mib > 0) {
                prefix_cache_opts.dir = target_dir;
                prefix_cache_opts.disk_budget_bytes = disk_sel.disk_budget_mib << 20;
                std::fprintf(stderr,
                             "[extensa] auto-config: prefix_cache_disk=%llu MiB in %s "
                             "(free disk %.1f GiB >= 16 GiB; override with --prefix-cache-disk-mib 0)\n",
                             static_cast<unsigned long long>(disk_sel.disk_budget_mib),
                             prefix_cache_opts.dir.c_str(),
                             static_cast<double>(avail_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    std::string err;
    const bool use_fast_load = fast_load_env_enabled();
    std::unique_ptr<AsyncGpuWake> initial_gpu_wake;
    if (use_fast_load) {
        initial_gpu_wake = std::make_unique<AsyncGpuWake>();
        initial_gpu_wake->start(0);
        prefetch_dflash_async(dflash_dir);
    }

    std::vector<std::string> api_keys;
    if (!api_key_file.empty()) {
        if (!load_api_key_file(api_key_file, api_keys, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<DFlash2Drafter> drafter;
    std::unique_ptr<Qwen4Weights> weights;
    std::unique_ptr<Qwen4Engine> engine;
    server::ServeEngine facade;

    const char* bf16_env = std::getenv("EXTENSA_DENSE_BF16");
    const bool dense_bf16 = (bf16_env != nullptr && bf16_env[0] == '1');
    const uint64_t model_fp = prefix_cache_opts.enabled()
                                  ? compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                              dflash_dir, dense_bf16)
                                  : 0ull;

    bool eff_q4_kv = q4_kv;
    bool kv_auto_resolved = kv_mode_explicit;

    auto wake_up = [&](std::string& werr) -> server::ServeEngine* {
        if (engine) return &facade;
        DeviceInfo dev{};
        auto w = std::make_unique<Qwen4Weights>();
        w->expert_store = expert_store;
        w->lora_dir = lora_dir;
        w->lora_scale = lora_scale;

        if (use_fast_load) {
            std::unique_ptr<AsyncGpuWake> gpu_wake = std::move(initial_gpu_wake);
            if (!gpu_wake) {
                gpu_wake = std::make_unique<AsyncGpuWake>();
                gpu_wake->start(0);
                prefetch_dflash_async(dflash_dir);
            }
            if (!w->preload_host(model_dir, direct_ple, &gpu_wake->done, werr)) {
                return nullptr;
            }
            if (!gpu_wake->wait(dev, werr)) return nullptr;
        } else {
            if (!query_device_info(0, dev, werr)) return nullptr;
        }

        // --ctx auto and --kv-mode auto are decided inside Qwen4Engine::init() once the expert slot count is known
        // (the weights see INT8 and the largest context until then). The first wake pins both, so an idle-sleep
        // re-wake keeps the context and KV mode the server already advertised.
        const bool kv_auto = !kv_auto_resolved;
        if (kv_auto) eff_q4_kv = false;
        w->q4_kv = eff_q4_kv;
        const uint32_t load_ctx = ctx_auto ? Qwen4Engine::kMaxCtxTokens : ctx_tokens;

        if (!dflash_dir.empty()) {
            auto df = std::make_unique<DFlash2Drafter>();
            std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dflash_dir.c_str());
            if (!df->load(dflash_dir, werr)) return nullptr;
            df->set_shadow_tokenizer(&tok);
            std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (loaded in %.2fs)\n",
                         static_cast<double>(df->vram_bytes()) / (1024.0 * 1024.0), df->load_sec());
            drafter = std::move(df);
        }

        if (ctx_auto) {
            std::fprintf(stderr, "[extensa] loading %s for OpenAI server (ctx=auto)...\n", model_dir.c_str());
        } else {
            std::fprintf(stderr, "[extensa] loading %s for OpenAI server (ctx=%u)...\n", model_dir.c_str(), ctx_tokens);
        }
        if (!w->load(model_dir, dev, load_ctx, direct_ple, werr, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
            drafter.reset();
            return nullptr;
        }
        auto eng = std::make_unique<Qwen4Engine>();
        Qwen4Engine::AutoFitRequest auto_fit{};
        auto_fit.ctx = ctx_auto;
        auto_fit.kv = kv_auto;
        if (!eng->init(w.get(), ctx_tokens, werr, (drafter && drafter->is_loaded()) ? drafter.get() : nullptr,
                       vram_headroom_mib, ple_cache_mb, eff_q4_kv, auto_fit)) {
            w.reset();
            drafter.reset();
            return nullptr;
        }
        log_auto_fit_qwen4(*eng, ctx_auto, kv_auto);
        eff_q4_kv = eng->q4_kv();
        kv_auto_resolved = true;
        ctx_tokens = eng->max_ctx();
        ctx_auto = false;
        eng->set_spec_window(spec_window);
        if (spec_relaxed_set) {
            eng->set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
        }
        if (prefix_cache_opts.enabled()) {
            std::string derr;
            if (!eng->configure_disk_prefix_cache(prefix_cache_opts, model_fp, derr)) {
                std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
            }
        }
        const std::string warm_path = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
        uint32_t warm_loaded = 0;
        const auto t_warm0 = std::chrono::steady_clock::now();
        std::string wwarn;
        (void) eng->load_warm_profile(warm_path, wwarn, &warm_loaded);
        const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
        std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                     w->dense_load_sec, w->experts_load_sec, w->expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                     warm_loaded, warm_sec, eng->q4_kv() ? "INT4" : "INT8", w->lora_loaded ? " [LoRA ON]" : "",
                     eng->has_drafter() ? " [DFlash2 ON]" : "");
        if (eng->disk_prefix_cache_enabled()) {
            const auto rc = eng->radix_cache_stats();
            std::fprintf(stderr, "[extensa] disk prefix-cache: %u checkpoints (%.1f / %.0f MiB, v3 %s) in %s\n",
                         rc.disk_checkpoints,
                         static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0),
                         prefix_cache_opts.write_mode == DiskPrefixCacheWriteMode::Eager ? "eager" : "lazy",
                         prefix_cache_opts.dir.c_str());
        }
        weights = std::move(w);
        engine = std::move(eng);
        facade = server::bind_serve_engine(engine.get());
        facade.validate_image_fn = [](const void*, server::RawImagePayload& img, std::string& derr) -> bool {
            if (img.decoded_width > 0 && img.decoded_height > 0 &&
                img.decoded_rgb.size() == static_cast<size_t>(img.decoded_width) * img.decoded_height * 3u) {
                return true;
            }
            RgbImage decoded;
            if (!decode_image_bytes(img.bytes.data(), img.bytes.size(), decoded, derr)) {
                return false;
            }
            img.decoded_width = decoded.width;
            img.decoded_height = decoded.height;
            img.decoded_rgb = std::move(decoded.pixels);
            img.bytes.clear();
            img.bytes.shrink_to_fit();
            return true;
        };
        facade.prefill_multimodal_raw_fn = [](void* p,
                                              const std::vector<int32_t>& ids,
                                              const std::vector<server::RawImagePayload>& raw_imgs,
                                              std::vector<int32_t>& out_expanded,
                                              uint32_t& out_cached,
                                              std::string& perr,
                                              uint32_t sys_hint,
                                              CancelCheck cancel,
                                              bool* out_cancelled) -> bool {
            std::vector<RgbImage> decoded;
            decoded.reserve(raw_imgs.size());
            for (const auto& r : raw_imgs) {
                RgbImage img;
                if (r.decoded_width > 0 && r.decoded_height > 0 &&
                    r.decoded_rgb.size() == static_cast<size_t>(r.decoded_width) * r.decoded_height * 3u) {
                    img.width = r.decoded_width;
                    img.height = r.decoded_height;
                    img.pixels = r.decoded_rgb;
                } else if (!decode_image_bytes(r.bytes.data(), r.bytes.size(), img, perr)) {
                    return false;
                }
                decoded.push_back(std::move(img));
            }
            return static_cast<Qwen4Engine*>(p)->prefill_multimodal_cached(
                ids, decoded, out_expanded, out_cached, perr, sys_hint, cancel, out_cancelled);
        };
        return &facade;
    };

    const std::string warm_path_save = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
    auto flush_before_teardown = [&]() {
        if (!engine) return;
        if (engine->disk_prefix_cache_enabled()) {
            std::string cerr;
            if (!engine->flush_disk_prefix_cache(cerr)) {
                std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", cerr.c_str());
            }
        }
        if (!warm_path_save.empty()) {
            std::string serr;
            (void) engine->save_warm_profile(warm_path_save, serr);
        }
    };
    auto sleep_now = [&]() {
        if (!engine && !weights && !drafter) return;
        flush_before_teardown();
        std::fprintf(stderr, "[extensa] idle-sleep triggered: releasing VRAM & host expert RAM...\n");
        facade = server::ServeEngine{};
        engine.reset();
        drafter.reset();
        weights.reset();
        ops::q6_clear_bitplane_registry();
        ops::reset_sm61_q8_scratch_state(/*free_device_mem=*/false);
        cuda_device_reset();
        std::fprintf(stderr, "[extensa] sleeping (0 MiB VRAM); listening for next request.\n");
    };

    if (!wake_up(err)) {
        std::fprintf(stderr, "startup load error: %s\n", err.c_str());
        return 1;
    }

    server::ServerConfig scfg;
    scfg.host = host;
    scfg.port = port;
    scfg.model_id = model_name;
    scfg.default_effort = effort;
    scfg.max_ctx = ctx_tokens;
    scfg.idle_sleep_sec = idle_sleep_sec;
    scfg.default_temperature = default_temp;
    scfg.default_top_p = default_top_p;
    scfg.default_top_k = default_top_k;
    scfg.api_keys = std::move(api_keys);
    scfg.cors_origin = cors_origin;

    server::ServerHooks hooks;
    hooks.ensure_awake = wake_up;
    hooks.sleep_now = sleep_now;
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() -> server::ServeEngine* { return engine ? &facade : nullptr; };

    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    server::secure_wipe_string(scfg.api_key);
    for (auto& k : scfg.api_keys) server::secure_wipe_string(k);
    scfg.api_keys.clear();
    if (rc != 0 && !err.empty()) {
        std::fprintf(stderr, "server error: %s\n", err.c_str());
    }
    flush_before_teardown();
    facade = server::ServeEngine{};
    engine.reset();
    drafter.reset();
    weights.reset();
    return rc;
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_INKLING2_MINI

int cmd_inspect_inkling2(const std::string& model_dir, uint32_t ctx_tokens) {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;

    std::string err;
    Inkling2Config cfg;
    if (!load_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::string mismatch;
    if (!cfg.matches_mini_shape(mismatch)) {
        std::fprintf(stderr, "error: shape mismatch: %s\n", mismatch.c_str());
        return 1;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::printf("Model directory: %s\n", model_dir.c_str());
    std::printf("Architecture:    %s (%u physical layers -> %u visits: %u local SWA + %u global, H=%u, E=%u top-%u, V=%u)\n",
                cfg.model_type.c_str(), cfg.num_hidden_layers, Inkling2MiniShape::kNumVisits,
                Inkling2MiniShape::kNumLocalVisits, Inkling2MiniShape::kNumGlobalVisits,
                cfg.hidden_size, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.unpadded_vocab_size);
    std::printf("Safetensors:     %zu shards, %zu tensors, %.2f GiB total\n",
                ar.shards().size(), ar.tensors().size(),
                static_cast<double>(ar.total_tensor_bytes()) / (1024.0 * 1024.0 * 1024.0));

    auto plan = compute_memory_plan(cfg, dev, ctx_tokens);
    print_memory_plan(plan, dev);
    return 0;
}

int cmd_load_test_inkling2(const std::string& model_dir, uint32_t ctx_tokens) {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const uint64_t free_before = dev.vram_free_bytes;

    Inkling2Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, err, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    Inkling2Engine eng;
    if (!eng.init(&w, ctx_tokens, err)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }

    uint64_t free_after = 0, total_after = 0;
    if (!query_vram_usage(free_after, total_after, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("\n=== Extensa Inkling-2-Mini Real-Model Load Verified ===\n");
    std::printf("  Dense NVFP4 VRAM:       %.2f / %.2f GiB used (loaded & quantized in %.2fs)\n",
                gib(w.dense_vram.used()), gib(w.dense_vram.capacity()), w.dense_load_sec);
    std::printf("  Host NVFP4 Experts:     %.2f GiB (3,072 slots packed in %.2fs, pinned=%s)\n",
                gib(w.pinned_experts.capacity()), w.experts_load_sec,
                w.pinned_experts.is_pinned() ? "yes" : "pageable-safe");
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, loop core pre-warmed)\n",
                w.expert_cache_slots, Inkling2MiniShape::kTotalExperts, gib(w.expert_cache_vram.capacity()));
    std::printf("  Live VRAM free:         %.2f GiB -> %.2f GiB (delta %.2f GiB)\n",
                gib(free_before), gib(free_after),
                gib(free_before > free_after ? free_before - free_after : 0));
    return 0;
}

int cmd_generate_inkling2(const std::string& model_dir,
                          const std::string& prompt,
                          const std::vector<int32_t>& pretokenized_ids,
                          const std::string& effort,
                          uint32_t ctx_tokens,
                          uint32_t max_tokens,
                          float temperature,
                          float top_p,
                          int32_t top_k,
                          float rep_penalty,
                          uint64_t seed,
                          bool raw_prompt,
                          uint64_t vram_headroom_mib,
                          bool json_object_mode,
                          const std::string& json_schema_file) {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    tokenizer::TiktokenTokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> prompt_ids;
    if (!pretokenized_ids.empty()) {
        prompt_ids = pretokenized_ids;
    } else if (raw_prompt) {
        prompt_ids = tok.encode(prompt, /*allow_special=*/true);
    } else {
        std::vector<tokenizer::ChatMessage> msgs = {{"user", prompt, ""}};
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        prompt_ids = tok.encode_chat(msgs, opts);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "error: prompt encoded to 0 tokens\n");
        return 1;
    }

    std::fprintf(stderr, "[extensa] loading Inkling-2-Mini from %s (ctx=%u, prompt=%zu tok)...\n",
                 model_dir.c_str(), ctx_tokens, prompt_ids.size());
    Inkling2Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, err, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Inkling2Engine eng;
    if (!eng.init(&w, ctx_tokens, err, vram_headroom_mib)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots\n",
                 w.dense_load_sec, w.experts_load_sec, w.expert_cache_slots, Inkling2MiniShape::kTotalExperts);

    eng.reset_stats();
    const auto t_pf0 = std::chrono::steady_clock::now();
    if (!eng.forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err)) {
        std::fprintf(stderr, "prefill error: %s\n", err.c_str());
        return 1;
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const auto pf_stats = eng.stats();
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%)\n",
                 prompt_ids.size(), pf_sec, prompt_ids.size() / std::max(pf_sec, 1e-6),
                 100.0 * pf_stats.expert_cache_hits /
                     std::max<uint64_t>(1, pf_stats.expert_cache_hits + pf_stats.expert_cache_misses));

    eng.reset_stats();
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.repetition_penalty = rep_penalty;
    sp.seed = seed;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);

    std::unique_ptr<server::JsonGrammarRunner> grammar_runner;
    if (json_object_mode || !json_schema_file.empty()) {
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "cannot open --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const auto parsed = json::parse(txt);
            if (!parsed.ok || !parsed.value.is_object()) {
                std::fprintf(stderr, "invalid JSON in --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            server::JsonSchemaGrammar gram;
            if (!server::JsonSchemaGrammar::from_json_schema(parsed.value, gram, err)) {
                std::fprintf(stderr, "invalid JSON schema: %s\n", err.c_str());
                return 1;
            }
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                std::move(gram), &tok, Inkling2MiniShape::kEosTokenId, Inkling2MiniShape::kEotTokenId);
        } else {
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                server::JsonSchemaGrammar::make_json_object(), &tok,
                Inkling2MiniShape::kEosTokenId, Inkling2MiniShape::kEotTokenId);
        }
        const int32_t content_txt_id = tok.special_id("<|content_text|>");
        if (!raw_prompt && content_txt_id >= 0) {
            grammar_runner->set_activate_after(content_txt_id);
        }
    }

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner) (void) grammar_runner->accept_token(tid);
        const std::string piece = tok.decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (max_tokens > 0) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
            return 1;
        }
        if (cur_tok != Inkling2MiniShape::kEosTokenId && cur_tok != Inkling2MiniShape::kEotTokenId) {
            emit_tok(cur_tok);
            while (generated.size() < max_tokens) {
                if (!eng.forward_token(cur_tok, /*compute_logits=*/true, err)) {
                    std::fprintf(stderr, "\ndecode error: %s\n", err.c_str());
                    return 1;
                }
                if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
                    std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
                    return 1;
                }
                if (cur_tok == Inkling2MiniShape::kEosTokenId || cur_tok == Inkling2MiniShape::kEotTokenId) {
                    break;
                }
                emit_tok(cur_tok);
            }
        }
    }
    std::printf("\n");
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const auto ds = eng.stats();
    const double hit_pct = 100.0 * ds.expert_cache_hits /
                           std::max<uint64_t>(1, ds.expert_cache_hits + ds.expert_cache_misses);
    std::fprintf(stderr,
                 "[extensa] decode: %zu tok in %.2fs (%.2f tok/s | cache hit %.1f%% | miss_cpu %.1fms)\n",
                 generated.size(), dec_sec, generated.size() / std::max(dec_sec, 1e-6),
                 hit_pct, ds.miss_cpu_ms);
    return 0;
}

int cmd_dump_logits_inkling2(const std::string& model_dir,
                             const std::string& prompt,
                             const std::vector<int32_t>& pretokenized_ids,
                             const std::string& out_path,
                             uint32_t ctx_tokens) {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    tokenizer::TiktokenTokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids = !pretokenized_ids.empty() ? pretokenized_ids : tok.encode(prompt, /*allow_special=*/true);
    if (ids.empty()) {
        std::fprintf(stderr, "error: 0 tokens\n");
        return 1;
    }

    Inkling2Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, err, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Inkling2Engine eng;
    if (!eng.init(&w, ctx_tokens, err)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    std::vector<float> row;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!eng.forward_token(ids[i], /*compute_logits=*/true, err)) {
            std::fprintf(stderr, "forward_token error at %zu: %s\n", i, err.c_str());
            return 1;
        }
        if (!eng.copy_logits_to_host(row, err)) {
            std::fprintf(stderr, "copy_logits error: %s\n", err.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each) to %s (slots=%u)\n",
                 ids.size(), row.size(), out_path.c_str(), w.expert_cache_slots);
    return 0;
}

int cmd_serve_inkling2(const std::string& model_dir,
                       const std::string& host,
                       uint16_t port,
                       const std::string& model_name,
                       const std::string& api_key_file,
                       const std::string& cors_origin,
                       uint32_t idle_sleep_sec,
                       float default_temp,
                       float default_top_p,
                       int32_t default_top_k,
                       const std::string& effort,
                       uint32_t ctx_tokens,
                       uint64_t vram_headroom_mib) {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;

    std::string err;
    std::vector<std::string> api_keys;
    if (!api_key_file.empty()) {
        if (!load_api_key_file(api_key_file, api_keys, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    tokenizer::TiktokenTokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<Inkling2Weights> weights;
    std::unique_ptr<Inkling2Engine> engine;
    server::ServeEngine facade;

    auto wake_up = [&](std::string& werr) -> server::ServeEngine* {
        if (engine) return &facade;
        DeviceInfo dev{};
        if (!query_device_info(0, dev, werr)) return nullptr;

        std::fprintf(stderr, "[extensa] loading Inkling-2-Mini from %s for OpenAI server (ctx=%u)...\n",
                     model_dir.c_str(), ctx_tokens);
        auto w = std::make_unique<Inkling2Weights>();
        if (!w->load(model_dir, dev, ctx_tokens, werr, /*defer_expert_cache=*/true)) {
            return nullptr;
        }
        auto eng = std::make_unique<Inkling2Engine>();
        if (!eng->init(w.get(), ctx_tokens, werr, vram_headroom_mib)) {
            w.reset();
            return nullptr;
        }
        std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots\n",
                     w->dense_load_sec, w->experts_load_sec, w->expert_cache_slots, Inkling2MiniShape::kTotalExperts);
        weights = std::move(w);
        engine = std::move(eng);
        facade = server::bind_serve_engine(engine.get());
        return &facade;
    };

    auto sleep_now = [&]() {
        if (!engine && !weights) return;
        std::fprintf(stderr, "[extensa] idle-sleep triggered: releasing VRAM & host expert RAM...\n");
        facade = server::ServeEngine{};
        engine.reset();
        weights.reset();
        ops::q6_clear_bitplane_registry();
        ops::reset_sm61_q8_scratch_state(/*free_device_mem=*/false);
        cuda_device_reset();
        std::fprintf(stderr, "[extensa] sleeping (0 MiB VRAM); listening for next request.\n");
    };

    if (!wake_up(err)) {
        std::fprintf(stderr, "startup load error: %s\n", err.c_str());
        return 1;
    }

    server::ServerConfig scfg;
    scfg.host = host;
    scfg.port = port;
    scfg.model_id = model_name;
    scfg.default_effort = effort;
    scfg.max_ctx = ctx_tokens;
    scfg.idle_sleep_sec = idle_sleep_sec;
    scfg.default_temperature = default_temp;
    scfg.default_top_p = default_top_p;
    scfg.default_top_k = default_top_k;
    scfg.api_keys = std::move(api_keys);
    scfg.cors_origin = cors_origin;

    server::ServerHooks hooks;
    hooks.ensure_awake = wake_up;
    hooks.sleep_now = sleep_now;
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() -> server::ServeEngine* { return engine ? &facade : nullptr; };

    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    server::secure_wipe_string(scfg.api_key);
    for (auto& k : scfg.api_keys) server::secure_wipe_string(k);
    scfg.api_keys.clear();
    if (rc != 0 && !err.empty()) {
        std::fprintf(stderr, "server error: %s\n", err.c_str());
    }
    facade = server::ServeEngine{};
    engine.reset();
    weights.reset();
    return rc;
}

#endif  // EXTENSA_MODEL_INKLING2_MINI

}  // namespace

int main(int argc, char** argv) {
    {
        // Per-layer / per-round switches (EXTENSA_ENV) are read once: this binary never changes its environment.
        // EXTENSA_ENV_CACHE_ALL=0 (or EXTENSA_ENV_PER_ROUND=1) reads them on every call, as before.
        const char* pr = std::getenv("EXTENSA_ENV_PER_ROUND");
        const char* ca = std::getenv("EXTENSA_ENV_CACHE_ALL");
        const bool off = (pr != nullptr && pr[0] != '\0' && std::atoi(pr) != 0) ||
                         (ca != nullptr && ca[0] != '\0' && std::atoi(ca) == 0);
        extensa::env_cache_flag().store(!off, std::memory_order_relaxed);
    }
    if (argc < 3) {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string model_dir = argv[2];
    uint32_t ctx_tokens = 16384;
    bool ctx_set = false;   // --ctx given (N or auto)
    bool ctx_auto = false;  // --ctx auto given
    uint32_t max_tokens = 128;
    float temperature = 0.0f;
    bool temp_set = false;
    float top_p = 0.95f;
    int32_t top_k = 40;
    float rep_penalty = 1.0f;
    uint64_t seed = 42ull;
    std::string prompt;
    std::string prompt_file;
    std::string prompt_ids_file;
    std::vector<std::string> image_paths;
    std::string out_path;
    std::string lora_dir;
    float lora_scale = 1.0f;
    std::string dflash_dir;
    uint32_t spec_window = 8;
    bool spec_relaxed_set = false;
    float spec_relaxed_tau = 0.0f;
    float spec_relaxed_entropy = 1.2f;
    std::string expert_profile;
    std::string effort = "low";
    std::string host = "127.0.0.1";
    uint16_t port = 8087;
    std::string model_name;
    std::string api_key_file;
    std::string cors_origin;
    uint32_t idle_sleep_sec = 0;
    bool direct_ple = true;
    bool q4_kv = false;
    bool kv_mode_explicit = false;
    bool raw_prompt = false;
    bool profile = false;
    bool json_object_mode = false;
    std::string json_schema_file;
    uint64_t vram_headroom_mib = 64;
    uint32_t ple_cache_mb = 0;
    std::string expert_store_mode;
    std::string expert_store_path;
    std::string prefix_cache_dir;
    std::string prefix_cache_disk_mib;
    bool headroom_set = false;
    SkipEvalOpts skip_eval;

    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--arms" && i + 1 < argc) {
            skip_eval.arms = split_str(argv[++i], ';');
            continue;
        }
        if (a == "--temps" && i + 1 < argc) {
            skip_eval.temps.clear();
            for (const auto& t : split_str(argv[++i], ',')) skip_eval.temps.push_back(std::strtof(t.c_str(), nullptr));
            continue;
        }
        if (a == "--tf-tokens" && i + 1 < argc) {
            skip_eval.tf_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            continue;
        }
        if (a == "--tf-file" && i + 1 < argc) {
            skip_eval.tf_file = argv[++i];
            continue;
        }
        if (a == "--prompt-list" && i + 1 < argc) {
            skip_eval.prompt_list = argv[++i];
            continue;
        }
        if (a == "--gen-arms" && i + 1 < argc) {
            skip_eval.gen_arms = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            continue;
        }
        if (a == "--warmup") {
            skip_eval.warmup = true;
            continue;
        }
        if (a == "--tf-live") {
            skip_eval.tf_live = true;
            continue;
        }
        if (a == "--tf-reprefill") {
            skip_eval.reprefill = true;
            continue;
        }
        if (a == "--gen-frozen") {
            skip_eval.gen_frozen = true;
            continue;
        }
        if (a == "--no-gen") {
            skip_eval.no_gen = true;
            continue;
        }
        if (a == "--rot" && i + 1 < argc) {
            skip_eval.rot = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            continue;
        }
        if (a == "--ctx" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            ctx_set = true;
            ctx_auto = ascii_iequals(v, "auto");
            if (!ctx_auto && !parse_u32_cli(v, ctx_tokens, 1u, 1048576u)) {
                std::fprintf(stderr, "invalid --ctx (expected 'auto' or integer in 1..1048576)\n");
                return 2;
            }
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (a == "--prompt-ids-file" && i + 1 < argc) {
            prompt_ids_file = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--lora" && i + 1 < argc) {
            lora_dir = argv[++i];
        } else if (a == "--lora-scale" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], lora_scale)) {
                std::fprintf(stderr, "invalid --lora-scale (must be finite)\n");
                return 2;
            }
        } else if (a == "--dflash" && i + 1 < argc) {
            dflash_dir = argv[++i];
        } else if (a == "--spec-window" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], spec_window, 1u, 64u)) {
                std::fprintf(stderr, "invalid --spec-window (expected integer in 1..64)\n");
                return 2;
            }
        } else if (a == "--spec-relaxed") {
            spec_relaxed_set = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const char* raw = argv[++i];
#ifdef EXTENSA_MODEL_QWEN4_MOE
                extensa::models::qwen4_moe::SpecRelaxedConfig parsed{};
                if (!extensa::models::qwen4_moe::parse_spec_relaxed_spec(raw, parsed)) {
                    std::fprintf(stderr, "invalid --spec-relaxed '%s' (expected TAU or TAU/H, e.g. 0.5/1.2 or 0)\n", raw);
                    return 2;
                }
                spec_relaxed_tau = parsed.tau;
                spec_relaxed_entropy = parsed.min_entropy;
#else
                (void) raw;
#endif
            } else {
                spec_relaxed_tau = 0.5f;
                spec_relaxed_entropy = 1.2f;
            }
        } else if (a == "--expert-profile" && i + 1 < argc) {
            expert_profile = argv[++i];
        } else if (a == "--effort" && i + 1 < argc) {
            effort = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], max_tokens, 1u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --max-tokens (expected positive integer)\n");
                return 2;
            }
        } else if (a == "--temp" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], temperature) || temperature < 0.0f) {
                std::fprintf(stderr, "invalid --temp (expected finite number >= 0)\n");
                return 2;
            }
            temp_set = true;
        } else if (a == "--top-p" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], top_p) || top_p <= 0.0f || top_p > 1.0f) {
                std::fprintf(stderr, "invalid --top-p (expected finite number in (0, 1])\n");
                return 2;
            }
        } else if (a == "--top-k" && i + 1 < argc) {
            if (!parse_i32_cli(argv[++i], top_k, 0, INT32_MAX)) {
                std::fprintf(stderr, "invalid --top-k (expected non-negative integer)\n");
                return 2;
            }
        } else if (a == "--rep-penalty" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], rep_penalty) || rep_penalty <= 0.0f) {
                std::fprintf(stderr, "invalid --rep-penalty (expected finite number > 0)\n");
                return 2;
            }
        } else if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], seed)) {
                std::fprintf(stderr, "invalid --seed (expected unsigned integer)\n");
                return 2;
            }
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            uint32_t p32 = 0;
            if (!parse_u32_cli(argv[++i], p32, 0u, 65535u)) {
                std::fprintf(stderr, "invalid --port (expected integer in 0..65535)\n");
                return 2;
            }
            port = static_cast<uint16_t>(p32);
        } else if (a == "--model-name" && i + 1 < argc) {
            model_name = argv[++i];
        } else if (a == "--api-key-file" && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (a == "--cors-origin" && i + 1 < argc) {
            cors_origin = argv[++i];
        } else if (a == "--idle-sleep" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], idle_sleep_sec, 0u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --idle-sleep (expected unsigned integer seconds)\n");
                return 2;
            }
        } else if (a == "--vram-headroom" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], vram_headroom_mib)) {
                std::fprintf(stderr, "invalid --vram-headroom (expected unsigned integer MiB)\n");
                return 2;
            }
            headroom_set = true;
        } else if (a == "--ple-cache-mb" && i + 1 < argc) {
            uint32_t v = 0;
            if (!parse_u32_cli(argv[++i], v, 1u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --ple-cache-mb (expected positive integer)\n");
                return 2;
            }
            ple_cache_mb = std::clamp<uint32_t>(v, 1u, 256u);
        } else if (a == "--expert-store" && i + 1 < argc) {
            expert_store_mode = argv[++i];
        } else if (a == "--expert-store-path" && i + 1 < argc) {
            expert_store_path = argv[++i];
        } else if (a == "--prefix-cache-dir" && i + 1 < argc) {
            prefix_cache_dir = argv[++i];
        } else if (a == "--prefix-cache-disk-mib" && i + 1 < argc) {
            prefix_cache_disk_mib = argv[++i];
        } else if (a == "--kv-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "int8") {
                q4_kv = false;
                kv_mode_explicit = true;
            } else if (mode == "int4") {
                q4_kv = true;
                kv_mode_explicit = true;
            } else if (mode == "auto") {
                q4_kv = false;
                kv_mode_explicit = false;
            } else {
                std::fprintf(stderr, "invalid --kv-mode '%s' (expected 'auto', 'int8', or 'int4')\n", mode.c_str());
                return 2;
            }
        } else if (a == "--buffered-ple") {
            direct_ple = false;
        } else if (a == "--raw") {
            raw_prompt = true;
        } else if (a == "--profile") {
            profile = true;
        } else if (a == "--json-object") {
            json_object_mode = true;
        } else if (a == "--json-schema" && i + 1 < argc) {
            json_schema_file = argv[++i];
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", a.c_str());
            return 2;
        }
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
        prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }

    std::vector<int32_t> pretokenized_ids;
    if (!prompt_ids_file.empty()) {
        std::ifstream ifs(prompt_ids_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-ids-file: %s\n", prompt_ids_file.c_str());
            return 2;
        }
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        while (pos < txt.size()) {
            while (pos < txt.size() && (txt[pos] == ',' || txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) {
                ++pos;
            }
            if (pos >= txt.size()) break;
            size_t end = pos;
            while (end < txt.size() && txt[end] >= '0' && txt[end] <= '9') ++end;
            if (end == pos) {
                std::fprintf(stderr, "malformed token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            int32_t tid = -1;
            if (!parse_i32_cli(std::string_view(txt).substr(pos, end - pos), tid, 0, INT32_MAX)) {
                std::fprintf(stderr, "invalid/out-of-range token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            pretokenized_ids.push_back(tid);
            pos = end;
        }
    }

#ifndef EXTENSA_MODEL_QWEN4_MOE
    (void) lora_dir;
    (void) lora_scale;
    (void) dflash_dir;
    (void) spec_window;
    (void) spec_relaxed_set;
    (void) spec_relaxed_tau;
    (void) spec_relaxed_entropy;
    (void) expert_profile;
    (void) direct_ple;
    (void) q4_kv;
    (void) kv_mode_explicit;
    (void) ctx_set;
    (void) profile;
    (void) ple_cache_mb;
#endif
#ifndef EXTENSA_MODEL_INKLING2_MINI
    (void) headroom_set;
#endif
    extensa::ExpertStoreOptions expert_store;
    {
        std::string serr;
        if (!extensa::resolve_expert_store_options(expert_store_mode, expert_store_path, expert_store, serr)) {
            std::fprintf(stderr, "%s\n", serr.c_str());
            return 2;
        }
    }
    extensa::DiskPrefixCacheOptions prefix_cache_opts;
    {
        std::string perr;
        if (!extensa::resolve_prefix_cache_options(prefix_cache_dir, prefix_cache_disk_mib, prefix_cache_opts, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 2;
        }
    }
    const char* env_prefix_mib = std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB");
    const bool prefix_cache_explicit =
        !prefix_cache_disk_mib.empty() || (env_prefix_mib != nullptr && env_prefix_mib[0] != '\0');
#ifndef EXTENSA_MODEL_QWEN4_MOE
    (void) prefix_cache_explicit;
#endif

    if (cmd == "tokenize") {
        if (prompt.empty()) {
            std::fprintf(stderr, "tokenize requires --prompt TEXT or --prompt-file PATH\n");
            return 2;
        }
        return cmd_tokenize(model_dir, prompt, effort);
    }
    std::string raw_type, detect_err;
    const ModelArch arch = detect_model_arch(model_dir, raw_type, detect_err);
    if (arch == ModelArch::Unknown) {
        std::fprintf(stderr, "error: %s\n", detect_err.c_str());
        return 1;
    }

    if (arch == ModelArch::Qwen4Moe) {
#ifdef EXTENSA_MODEL_QWEN4_MOE
        const std::string eff_name = model_name.empty() ? "qwen4-35b-a3b" : model_name;
        if (ctx_auto && cmd != "serve" && cmd != "generate") {
            std::fprintf(stderr, "error: --ctx auto is only supported by qwen4_moe serve and generate\n");
            return 2;
        }
        if (cmd == "inspect") return cmd_inspect_qwen4(model_dir, ctx_tokens, q4_kv);
        if (cmd == "load-test") return cmd_load_test_qwen4(model_dir, lora_dir, lora_scale, ctx_tokens, q4_kv, direct_ple, expert_store);
        if (cmd == "generate") {
            if (prompt.empty() && pretokenized_ids.empty() && image_paths.empty()) {
                std::fprintf(stderr, "generate requires --prompt TEXT, --prompt-file PATH, --prompt-ids-file PATH, or --image PATH\n");
                return 2;
            }
            return cmd_generate_qwen4(model_dir, lora_dir, lora_scale, dflash_dir, spec_window,
                                      spec_relaxed_set, spec_relaxed_tau, spec_relaxed_entropy,
                                      expert_profile, prompt,
                                      pretokenized_ids, image_paths, effort, ctx_tokens, ctx_auto, q4_kv, kv_mode_explicit,
                                      max_tokens, temperature, top_p, top_k, rep_penalty, seed, direct_ple, raw_prompt,
                                      profile, vram_headroom_mib, ple_cache_mb, json_object_mode, json_schema_file,
                                      expert_store, prefix_cache_opts);
        }
        if (cmd == "dump-logits") {
            if ((prompt.empty() && pretokenized_ids.empty()) || out_path.empty()) {
                std::fprintf(stderr, "dump-logits requires (--prompt|--prompt-file|--prompt-ids-file) and --out FILE.f32\n");
                return 2;
            }
            return cmd_dump_logits_qwen4(model_dir, lora_dir, lora_scale, prompt, pretokenized_ids, out_path,
                                         ctx_tokens, q4_kv, direct_ple, ple_cache_mb, expert_store);
        }
        if (cmd == "skip-eval") {
            if (prompt.empty() && skip_eval.prompt_list.empty()) {
                std::fprintf(stderr, "skip-eval requires --prompt, --prompt-file or --prompt-list\n");
                return 2;
            }
            return cmd_skip_eval_qwen4(model_dir, dflash_dir, expert_profile, prompt, raw_prompt, effort, ctx_tokens,
                                       q4_kv, direct_ple, vram_headroom_mib, ple_cache_mb, max_tokens, top_p, top_k, seed,
                                       expert_store, out_path, skip_eval);
        }
        if (cmd == "serve") {
            const float serve_temp = temp_set ? temperature : 0.7f;
            const bool serve_ctx_auto = ctx_auto || !ctx_set;  // serve without --ctx sizes the context to the GPU
            return cmd_serve_qwen4(model_dir, lora_dir, lora_scale, dflash_dir, spec_window,
                                   spec_relaxed_set, spec_relaxed_tau, spec_relaxed_entropy,
                                   expert_profile, host, port,
                                   eff_name, api_key_file, cors_origin, idle_sleep_sec, serve_temp, top_p, top_k, effort,
                                   ctx_tokens, serve_ctx_auto, q4_kv, kv_mode_explicit, direct_ple, vram_headroom_mib, ple_cache_mb,
                                   expert_store, prefix_cache_opts, prefix_cache_explicit);
        }
#else
        std::fprintf(stderr,
                     "error: checkpoint '%s' is model_type='%s' (qwen4_moe), which was not compiled into this binary "
                     "(compiled models: %s). Rebuild with: python3 configure.py --models=qwen4_moe && ninja\n",
                     model_dir.c_str(), raw_type.c_str(), compiled_models_list().c_str());
        return 1;
#endif
    } else if (arch == ModelArch::Inkling2Mini) {
        if (ctx_auto) {
            std::fprintf(stderr, "error: --ctx auto is only implemented for qwen4_moe checkpoints\n");
            return 2;
        }
        if (q4_kv) {
            std::fprintf(stderr, "error: --kv-mode int4 is only implemented for qwen4_moe checkpoints\n");
            return 2;
        }
        if (cmd != "inspect" && !lora_dir.empty()) {
            std::fprintf(stderr, "error: --lora is only implemented for qwen4_moe checkpoints\n");
            return 2;
        }
        if (cmd != "inspect" && expert_store.mode == extensa::ExpertStoreMode::Mmap) {
            std::fprintf(stderr, "error: --expert-store mmap is only implemented for qwen4_moe checkpoints\n");
            return 2;
        }
        if (cmd != "inspect" && prefix_cache_opts.enabled()) {
            std::fprintf(stderr, "error: --prefix-cache-disk-mib is only implemented for qwen4_moe checkpoints\n");
            return 2;
        }
#ifdef EXTENSA_MODEL_INKLING2_MINI
        const std::string eff_name = model_name.empty() ? "inkling-2-mini" : model_name;
        const uint64_t eff_headroom = headroom_set ? vram_headroom_mib : 128ull;
        if (cmd == "inspect") return cmd_inspect_inkling2(model_dir, ctx_tokens);
        if (cmd == "load-test") return cmd_load_test_inkling2(model_dir, ctx_tokens);
        if (cmd == "generate") {
            if (!image_paths.empty()) {
                std::fprintf(stderr, "error: --image is not supported by inkling2_mini\n");
                return 2;
            }
            if (prompt.empty() && pretokenized_ids.empty()) {
                std::fprintf(stderr, "generate requires --prompt TEXT, --prompt-file PATH, or --prompt-ids-file PATH\n");
                return 2;
            }
            return cmd_generate_inkling2(model_dir, prompt, pretokenized_ids, effort, ctx_tokens, max_tokens,
                                         temperature, top_p, top_k, rep_penalty, seed, raw_prompt, eff_headroom,
                                         json_object_mode, json_schema_file);
        }
        if (cmd == "dump-logits") {
            if ((prompt.empty() && pretokenized_ids.empty()) || out_path.empty()) {
                std::fprintf(stderr, "dump-logits requires (--prompt|--prompt-file|--prompt-ids-file) and --out FILE.f32\n");
                return 2;
            }
            return cmd_dump_logits_inkling2(model_dir, prompt, pretokenized_ids, out_path, ctx_tokens);
        }
        if (cmd == "serve") {
            const float serve_temp = temp_set ? temperature : 0.7f;
            return cmd_serve_inkling2(model_dir, host, port, eff_name, api_key_file, cors_origin, idle_sleep_sec,
                                      serve_temp, top_p, top_k, effort, ctx_tokens, eff_headroom);
        }
#else
        std::fprintf(stderr,
                     "error: checkpoint '%s' is model_type='%s' (inkling2_mini), which was not compiled into this binary "
                     "(compiled models: %s). Rebuild with: python3 configure.py --models=inkling2_mini && ninja\n",
                     model_dir.c_str(), raw_type.c_str(), compiled_models_list().c_str());
        return 1;
#endif
    }

    print_usage();
    return 2;
}
