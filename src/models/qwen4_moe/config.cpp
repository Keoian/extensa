#include "extensa/models/qwen4_moe/config.hpp"

#include "extensa/core/json.hpp"

#include <cstdio>
#include <cstdlib>

namespace extensa::models::qwen4_moe {

bool load_config(const std::string& model_dir, Qwen4Config& out, std::string& err) {
    const auto parsed = json::parse_file(model_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse config.json: " + parsed.error;
        return false;
    }
    const auto& root = parsed.value;
    out.model_type = root.get("model_type") ? root.get("model_type")->as_string_or("") : "";
    const auto* tc = root.get("text_config");
    if (!tc || !tc->is_object()) {
        err = "config.json missing text_config object";
        return false;
    }

    auto u32 = [&](std::string_view k, uint32_t def = 0) -> uint32_t {
        const auto* v = tc->get(k);
        return v ? static_cast<uint32_t>(v->as_i64(def)) : def;
    };

    out.hidden_size = u32("hidden_size");
    out.num_hidden_layers = u32("num_hidden_layers");
    out.num_attention_heads = u32("num_attention_heads");
    out.num_key_value_heads = u32("num_key_value_heads");
    out.head_dim = u32("head_dim");
    out.num_experts = u32("num_experts");
    out.num_experts_per_tok = u32("num_experts_per_tok");
    out.moe_intermediate_size = u32("moe_intermediate_size");
    out.shared_expert_intermediate_size = u32("shared_expert_intermediate_size");
    out.vocab_size = u32("vocab_size");
    out.hc_count = u32("hc_count", 4);
    out.hc_lowrank = u32("hc_lowrank", 256);
    out.max_position_embeddings = u32("max_position_embeddings", 1048576);
    out.indexer_budget = u32("indexer_budget", 2048);
    out.indexer_compress_ratio = u32("indexer_compress_ratio", 4);
    out.split_ngram_parts = u32("split_ngram_parts", 128);
    if (const auto* v = tc->get("rms_norm_eps")) out.rms_norm_eps = static_cast<float>(v->as_f64(1e-6));
    if (const auto* v = tc->get("partial_rotary_factor")) out.partial_rotary_factor = static_cast<float>(v->as_f64(0.25));
    if (const auto* rp = tc->get("rope_parameters")) {
        if (const auto* rt = rp->get("rope_theta")) out.rope_theta = rt->as_f64(1e7);
    }

    out.is_full_attn.clear();
    if (const auto* lt = tc->get("layer_types"); lt && lt->is_array()) {
        for (const auto& item : lt->as_array()) {
            out.is_full_attn.push_back(item.as_string_or("") == "full_attention");
        }
    }
    return true;
}

bool Qwen4Config::matches_a3b_shape(std::string& mismatch) const {
    using S = Qwen4A3BShape;
    if (model_type != "qwen4_moe") { mismatch = "model_type != qwen4_moe"; return false; }
    if (hidden_size != S::kHiddenSize) { mismatch = "hidden_size mismatch"; return false; }
    if (num_hidden_layers != S::kNumLayers) { mismatch = "num_hidden_layers mismatch"; return false; }
    if (num_attention_heads != S::kQsaQHeads) { mismatch = "num_attention_heads mismatch"; return false; }
    if (num_key_value_heads != S::kQsaKvHeads) { mismatch = "num_key_value_heads mismatch"; return false; }
    if (head_dim != S::kQsaHeadDim) { mismatch = "head_dim mismatch"; return false; }
    if (num_experts != S::kNumExperts) { mismatch = "num_experts mismatch"; return false; }
    if (num_experts_per_tok != S::kTopK) { mismatch = "num_experts_per_tok mismatch"; return false; }
    if (moe_intermediate_size != S::kMoeInter) { mismatch = "moe_intermediate_size mismatch"; return false; }
    if (vocab_size != S::kVocabSize) { mismatch = "vocab_size mismatch"; return false; }
    if (hc_count != S::kHcCount || hc_lowrank != S::kHcLowRank) { mismatch = "hc shape mismatch"; return false; }
    if (is_full_attn.size() != S::kNumLayers) { mismatch = "layer_types count mismatch"; return false; }
    for (uint32_t i = 0; i < S::kNumLayers; ++i) {
        if (is_full_attn[i] != S::is_qsa_layer(i)) {
            mismatch = "layer_types pattern mismatch at layer " + std::to_string(i);
            return false;
        }
    }
    return true;
}

DenseNvfp4Policy resolve_dense_nvfp4_policy(const DeviceInfo& dev, bool dense_bf16) {
    DenseNvfp4Policy pol{};
    if (dense_bf16) return pol;
    // Keep sm_61 Pascal (and unknown cc_major == 0 synthetic plans without explicit Blackwell) safe on Q6/MXFP8/FP8.
    if (dev.cc_major > 0 && dev.cc_major < 7) return pol;
    const bool default_shared_nvfp4 = (dev.cc_major >= 8);
    auto read_toggle = [](const char* env_name, bool def_val) -> bool {
        if (const char* v = std::getenv(env_name); v != nullptr && v[0] != '\0') {
            return std::atoi(v) != 0;
        }
        return def_val;
    };
    pol.shared_nvfp4 = read_toggle("EXTENSA_SHARED_NVFP4", default_shared_nvfp4);
    pol.qsa_nvfp4 = read_toggle("EXTENSA_QSA_NVFP4", false);
    pol.qsa_qo_nvfp4 = read_toggle("EXTENSA_QSA_QO_NVFP4", false);
    pol.hc_nvfp4 = read_toggle("EXTENSA_HC_NVFP4", false);
    pol.hc_up_nvfp4 = read_toggle("EXTENSA_HC_UP_NVFP4", false);
    return pol;
}

MemoryPlan compute_memory_plan(const Qwen4Config& /*cfg*/,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               bool fp8_dense,
                               bool q4_kv,
                               uint64_t headroom_mib) {
    using S = Qwen4A3BShape;
    MemoryPlan p;
    p.ctx_tokens = ctx_tokens;
    p.fp8_dense = fp8_dense;
    p.q4_kv = q4_kv;
    p.headroom_vram_bytes = headroom_mib << 20;

    const DenseNvfp4Policy nvfp4 = resolve_dense_nvfp4_policy(dev, /*dense_bf16=*/!fp8_dense);
    p.nvfp4_policy = nvfp4;

    // Exact dense weight bytes:
    //   - GDN (30L), PLE & lm_head: ALWAYS Q6_32 (25/32 B/w = 0.78125 B/w; NEVER 4-bit!)
    //   - shared_expert (40L): NVFP4 (9/16 B/w + row_scales, -55.78 MiB = +33 slots) on Blackwell when EXTENSA_SHARED_NVFP4=1,
    //     else Block-32 MXFP8 (33/32 B/w = 1.03125 B/w).
    //   - QSA (10L): optional NVFP4 (9/16 B/w, -59.61 MiB = +35 slots) when EXTENSA_QSA_NVFP4=1, else Q6_32.
    //   - HC (81 sites): optional NVFP4 (9/16 B/w, -106.31 MiB = +62 slots) when EXTENSA_HC_NVFP4=1, else Q6_32 down + FP8 up.
    const uint64_t q6_num = fp8_dense ? 25ull : 64ull;
    const uint64_t q6_den = 32ull;
    const uint64_t mxfp8_num = fp8_dense ? 33ull : 64ull;
    const uint64_t mxfp8_den = 32ull;
    const uint64_t nvfp4_num = 9ull;
    const uint64_t nvfp4_den = 16ull;
    const uint64_t q_mult = fp8_dense ? 1 : 2;
    const bool reclaim = fp8_dense && vram_reclaim_enabled();
    const bool reclaim_weights = reclaim && vram_reclaim_weights_enabled();
    const bool reclaim_v2 = reclaim && []() {
        if (const char* v = std::getenv("EXTENSA_VRAM_RECLAIM_V2"); v != nullptr && v[0] != '\0') {
            return std::atoi(v) != 0;
        }
        return true;
    }();
    const uint64_t gdn_mat = (static_cast<uint64_t>(S::kNumGdnLayers) *
                             (S::kGdnQkvDim + S::kGdnValDim + S::kGdnValDim) * S::kHiddenSize * q6_num) / q6_den;
    const uint64_t qsa_qo_weights = static_cast<uint64_t>(S::kNumQsaLayers) *
                                    (S::kQsaQProjOut + S::kQsaQDim) * S::kHiddenSize;
    const uint64_t qsa_rest_weights = static_cast<uint64_t>(S::kNumQsaLayers) *
                                      (2 * S::kQsaKvDim + S::kIdxProjOut) * S::kHiddenSize;
    const uint64_t qsa_qo_mat = (nvfp4.qsa_nvfp4 || nvfp4.qsa_qo_nvfp4)
                                    ? ((qsa_qo_weights * nvfp4_num) / nvfp4_den)
                                    : ((qsa_qo_weights * q6_num) / q6_den);
    const uint64_t qsa_rest_mat = nvfp4.qsa_nvfp4
                                      ? ((qsa_rest_weights * nvfp4_num) / nvfp4_den)
                                      : ((qsa_rest_weights * q6_num) / q6_den);
    const uint64_t qsa_mat = qsa_qo_mat + qsa_rest_mat;
    const uint64_t hc_sites = static_cast<uint64_t>(S::kNumLayers * 2 + 1);
    const uint64_t hc_one = static_cast<uint64_t>(S::kHcLowRank) * S::kHcStreamDim;
    const uint64_t hc_down_mat = nvfp4.hc_nvfp4
                                     ? ((hc_sites * hc_one * nvfp4_num) / nvfp4_den)
                                     : ((hc_sites * hc_one * q6_num) / q6_den);
    const uint64_t hc_up_mat = (nvfp4.hc_nvfp4 || nvfp4.hc_up_nvfp4)
                                   ? ((hc_sites * hc_one * nvfp4_num) / nvfp4_den)
                                   : (reclaim_weights ? ((hc_sites * hc_one * q6_num) / q6_den)
                                                      : (hc_sites * hc_one * q_mult));
    const uint64_t hc_mat = hc_down_mat + hc_up_mat;
    const uint64_t shared_weights = static_cast<uint64_t>(S::kNumLayers) *
                                    (3ull * S::kSharedInter * S::kHiddenSize);
    const uint64_t shared_mat = nvfp4.shared_nvfp4
                                    ? ((shared_weights * nvfp4_num) / nvfp4_den +
                                       static_cast<uint64_t>(S::kNumLayers) * (2ull * S::kSharedInter + S::kHiddenSize) * sizeof(float))
                                    : ((shared_weights * mxfp8_num) / mxfp8_den);
    const uint64_t lm_head_mat = (static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * q6_num) / q6_den;
    // Tightened small BF16/F32 tensors + Q6 row scales (verified exact usage: 80.7 MiB default, 56.35 MiB with reclaim_weights):
    // Reclaim V2 trims slack safely (82 -> 81 MiB default, 58 -> 56.75 MiB with reclaim_weights; >= 300 KiB safety margin).
    const uint64_t nvfp4_align_slack = nvfp4.any() ? (256ull << 10) : 0ull;
    const uint64_t small_bf16_base = fp8_dense
        ? (reclaim_weights
               ? (reclaim_v2 ? ((56ull << 20) + (768ull << 10)) : (58ull << 20))
               : (reclaim_v2 ? (81ull << 20) : (82ull << 20)))
        : (128ull << 20);
    const uint64_t small_bf16_and_scales = small_bf16_base + nvfp4_align_slack;
    p.dense_vram_bytes = gdn_mat + qsa_mat + hc_mat + shared_mat + lm_head_mat + small_bf16_and_scales;

    // Phase 9B GDN recurrent state: FP16 transposed (30 MiB across 30 layers) or FP32 fallback (60 MiB) + conv ring (4 MiB)
    p.gdn_state_fp16 = true;
    if (const char* env_f32 = std::getenv("EXTENSA_GDN_STATE_FP32"); env_f32 && env_f32[0] == '1' && env_f32[1] == '\0') {
        p.gdn_state_fp16 = false;
    }
    const uint64_t gdn_elem_bytes = p.gdn_state_fp16 ? 2ull : 4ull;
    p.gdn_state_vram_bytes = static_cast<uint64_t>(S::kNumGdnLayers) * S::kGdnValHeads * S::kGdnHeadDim * S::kGdnHeadDim * gdn_elem_bytes +
                             (4ull << 20);

    // Phase 8 Elastic Demand-Paged QSA KV + Compressed FP8 Indexer: 0 MiB static reservation!
    // Pages (1,024 tokens: INT8 = 10.63 MiB = 7 slots; INT4 = 5.94 MiB = 4 slots) are borrowed lazily from tail
    // expert slots and spill seamlessly to GPU-mapped pinned host RAM past the hot VRAM KV cap.
    p.qsa_kv_vram_bytes = 2ull << 20;

    // Runtime activations + scratch (with headroom for batched prefill).
    // B6 VRAM reclaim drops d_verify_gdn_qkv_ (-15.0 MiB), trims d_decode_pcie_stage_ (-3.38 MiB),
    // and shrinks DFlash2 KV ring BF16 -> INT8 (-5.16 MiB) = -23.54 MiB total.
    // Reclaim V2 (EXTENSA_VRAM_RECLAIM_V2=1) aliases d_decode_pcie_stage_ inside lifetime-disjoint d_logits_
    // (-3.38 MiB, expanding staging 2 -> 4 slots for free) and trims runtime_vram_ scratch slack (-1.50 MiB).
    p.workspace_vram_bytes = reclaim ? (reclaim_v2 ? (19ull << 20) : (24ull << 20)) : (48ull << 20);

    const bool use_sc6 = sc6_scales_enabled() && (dev.cc_major == 0 || dev.cc_major >= 7);
    p.sc6_scales = use_sc6;
    p.expert_slot_bytes = use_sc6 ? S::kSc6ExpertSlotBytes : S::kExpertSlotBytes;

    const uint64_t fixed_vram = p.dense_vram_bytes + p.gdn_state_vram_bytes + p.qsa_kv_vram_bytes +
                                p.workspace_vram_bytes + p.headroom_vram_bytes;
    const uint64_t avail_vram = dev.vram_free_bytes > 0 ? dev.vram_free_bytes : dev.vram_total_bytes;
    if (avail_vram > fixed_vram) {
        const uint64_t pool = avail_vram - fixed_vram;
        const uint64_t max_kv_pages = (static_cast<uint64_t>(ctx_tokens) + 1023ull) / 1024ull;
        const uint64_t slots_per_kv_page = q4_kv ? 4ull : 7ull;
        const uint64_t max_pool_slots = S::kTotalExperts + max_kv_pages * slots_per_kv_page;
        const uint32_t slots = static_cast<uint32_t>(std::min<uint64_t>(pool / p.expert_slot_bytes, max_pool_slots));
        p.expert_cache_slots = slots;
        p.expert_cache_vram_bytes = static_cast<uint64_t>(slots) * p.expert_slot_bytes;
    }

    p.pinned_experts_ram_bytes = static_cast<uint64_t>(S::kTotalExperts) * p.expert_slot_bytes;
    p.host_embed_ram_bytes = static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2;
    p.ple_ssd_bytes = 20480500000ull;  // ~19.07 GiB (exact value updated from archive in inspect/load)
    return p;
}

void print_memory_plan(const MemoryPlan& p, const DeviceInfo& dev) {
    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const uint64_t total_vram_used = p.dense_vram_bytes + p.gdn_state_vram_bytes + p.qsa_kv_vram_bytes +
                                     p.workspace_vram_bytes + p.expert_cache_vram_bytes;
    std::printf("\n=== Extensa Memory Plan (Qwen4-35B-A3B on %s) ===\n", dev.name.c_str());
    std::printf("  GPU: sm_%d%d, %d SMs, %.2f GiB total / %.2f GiB free, L2 %.1f MiB (persist %.1f MiB)\n",
                dev.cc_major, dev.cc_minor, dev.sm_count,
                gib(dev.vram_total_bytes), gib(dev.vram_free_bytes),
                mib(dev.l2_cache_bytes), mib(dev.max_persisting_l2_bytes));
    std::string dense_tag = "BF16";
    if (p.fp8_dense) {
        if (!p.nvfp4_policy.any()) {
            dense_tag = "Q6/MXFP8";
        } else {
            dense_tag = "Q6/NVFP4(";
            bool first = true;
            if (p.nvfp4_policy.shared_nvfp4) { dense_tag += "sh"; first = false; }
            if (p.nvfp4_policy.qsa_nvfp4) { if (!first) dense_tag += "+"; dense_tag += "qsa"; first = false; }
            else if (p.nvfp4_policy.qsa_qo_nvfp4) { if (!first) dense_tag += "+"; dense_tag += "qsa_qo"; first = false; }
            if (p.nvfp4_policy.hc_nvfp4) { if (!first) dense_tag += "+"; dense_tag += "hc"; }
            else if (p.nvfp4_policy.hc_up_nvfp4) { if (!first) dense_tag += "+"; dense_tag += "hc_up"; }
            dense_tag += ")";
        }
    }
    std::printf("  [VRAM] Dense weights (%s): %6.2f GiB\n", dense_tag.c_str(), gib(p.dense_vram_bytes));
    std::printf("  [VRAM] GDN state (%s, L2-fit):  %6.1f MiB (constant at any ctx)\n",
                p.gdn_state_fp16 ? "FP16" : "FP32", mib(p.gdn_state_vram_bytes));
    std::printf("  [VRAM] QSA KV @ %uK (%s):    %6.1f MiB static (%u slots/1K page + 0.32 MiB/1K FP8 idx)\n",
                p.ctx_tokens / 1024, p.q4_kv ? "INT4 elastic" : "INT8 elastic", mib(p.qsa_kv_vram_bytes),
                p.q4_kv ? 4u : 7u);
    std::printf("  [VRAM] Workspace / scratch:       %6.1f MiB\n", mib(p.workspace_vram_bytes));
    std::printf("  [VRAM] Unified Expert Cache:      %6.2f GiB (%u / %u slots = %.1f%%%s)\n",
                gib(p.expert_cache_vram_bytes), p.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                100.0 * p.expert_cache_slots / Qwen4A3BShape::kTotalExperts,
                p.sc6_scales ? ", SC6" : "");
    std::printf("  [VRAM] Planned Total / Headroom:  %6.2f GiB / %.0f MiB\n", gib(total_vram_used), mib(p.headroom_vram_bytes));
    std::printf("  [RAM ] Pinned NVFP4 Experts:      %6.2f GiB (GPU-mapped for dual-bus CPU+PCIe)\n", gib(p.pinned_experts_ram_bytes));
    std::printf("  [RAM ] Host embed_tokens (BF16):  %6.2f GiB\n", gib(p.host_embed_ram_bytes));
    std::printf("  [NVMe] PLE N-gram table (FP8):    %6.2f GiB (io_uring O_DIRECT, 0 GiB pinned RAM)\n", gib(p.ple_ssd_bytes));
}

}  // namespace extensa::models::qwen4_moe
