#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/env_once.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct Qwen4Config {
    std::string model_type;
    uint32_t hidden_size{0};
    uint32_t num_hidden_layers{0};
    uint32_t num_attention_heads{0};
    uint32_t num_key_value_heads{0};
    uint32_t head_dim{0};
    uint32_t num_experts{0};
    uint32_t num_experts_per_tok{0};
    uint32_t moe_intermediate_size{0};
    uint32_t shared_expert_intermediate_size{0};
    uint32_t vocab_size{0};
    uint32_t hc_count{0};
    uint32_t hc_lowrank{0};
    uint32_t max_position_embeddings{0};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};
    float partial_rotary_factor{0.25f};
    uint32_t indexer_budget{2048};
    uint32_t indexer_compress_ratio{4};
    uint32_t split_ngram_parts{128};
    std::vector<bool> is_full_attn;

    bool matches_a3b_shape(std::string& mismatch) const;
};

struct DenseNvfp4Policy {
    bool shared_nvfp4{false};  // EXTENSA_SHARED_NVFP4=1/0 (default 1 on sm_80+, auto 0 on <sm_80 / EXTENSA_DENSE_BF16=1)
    bool qsa_nvfp4{false};     // EXTENSA_QSA_NVFP4=1/0 (opt-in until KLD <= 0.025 verified)
    bool qsa_qo_nvfp4{false};  // EXTENSA_QSA_QO_NVFP4=1/0 (selective q_proj + o_proj NVFP4, opt-in for KLD gate)
    bool hc_nvfp4{false};      // EXTENSA_HC_NVFP4=1/0 (opt-in until KLD <= 0.025 verified)
    bool hc_up_nvfp4{false};   // EXTENSA_HC_UP_NVFP4=1/0 (selective hc.up NVFP4, opt-in for KLD gate)

    bool any() const { return shared_nvfp4 || qsa_nvfp4 || qsa_qo_nvfp4 || hc_nvfp4 || hc_up_nvfp4; }
};

inline bool vram_reclaim_enabled() {
    if (const char* v = EXTENSA_ENV("EXTENSA_VRAM_RECLAIM"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

// Opt-in dense weight compression (router_gate BF16->Q6_32, hc.up FP8->Q6_256).
// Kept OFF by default to preserve zero-KLD exact routing and native FP8-TC 1-launch decode HC.
inline bool vram_reclaim_weights_enabled() {
    if (const char* v = EXTENSA_ENV("EXTENSA_VRAM_RECLAIM_WEIGHTS"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return false;
}

inline bool cache_policy_v2_enabled() {
    if (const char* v = EXTENSA_ENV("EXTENSA_CACHE_POLICY_V2"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline bool df2_kv_int8_enabled() {
    if (const char* v = EXTENSA_ENV("EXTENSA_DF2_KV_INT8"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return vram_reclaim_enabled();
}

// Lossless 6-bit offset-packed UE4M3 scales for routed NVFP4 experts (EXTENSA_SC6_SCALES=1 default).
// Saves 48 KiB/expert (-480 MiB host RAM, +92..95 VRAM cache slots on 8 GB GPUs) with 0.0000 KLD!
inline bool sc6_scales_enabled() {
    if (const char* v = EXTENSA_ENV("EXTENSA_SC6_SCALES"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

DenseNvfp4Policy resolve_dense_nvfp4_policy(const DeviceInfo& dev, bool dense_bf16);

struct MemoryPlan {
    uint64_t dense_vram_bytes{0};
    uint64_t gdn_state_vram_bytes{0};
    uint64_t qsa_kv_vram_bytes{0};
    uint64_t workspace_vram_bytes{0};
    uint64_t headroom_vram_bytes{0};
    uint64_t expert_cache_vram_bytes{0};
    uint32_t expert_cache_slots{0};
    uint64_t expert_slot_bytes{Qwen4A3BShape::kExpertSlotBytes};
    uint64_t pinned_experts_ram_bytes{0};
    uint64_t host_embed_ram_bytes{0};
    uint64_t ple_ssd_bytes{0};
    uint32_t ctx_tokens{32768};
    bool fp8_dense{true};
    bool q4_kv{false};
    bool gdn_state_fp16{true};
    bool sc6_scales{false};
    DenseNvfp4Policy nvfp4_policy{};
};

bool load_config(const std::string& model_dir, Qwen4Config& out, std::string& err);
MemoryPlan compute_memory_plan(const Qwen4Config& cfg,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               bool fp8_dense,
                               bool q4_kv,
                               uint64_t headroom_mib = 256);

void print_memory_plan(const MemoryPlan& plan, const DeviceInfo& dev);

}  // namespace extensa::models::qwen4_moe
