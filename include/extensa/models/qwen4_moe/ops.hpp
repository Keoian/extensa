#pragma once

#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe {
struct DraftPosDist;
}  // namespace extensa::models::qwen4_moe

namespace extensa::models::qwen4_moe::kernels {

// Replicate BF16 token embeddings [batch, hidden] -> FP32 R[batch, hc, hidden].
bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev,
                                float* R_dev,
                                uint32_t hidden,
                                uint32_t hc,
                                void* stream,
                                std::string& err,
                                uint32_t batch = 1);

// Per-stream RMSNorm (batched across `batch` tokens): xn[b, c, d] = RMSNorm(R[b, c], eps) * gamma[c, d].
// If out_bf16_dev != nullptr, simultaneously emits BF16 copy in-register (eliminates separate F32->BF16 pass!).
bool rmsnorm_per_stream(const float* in_dev,
                        const float* gamma_dev,
                        float* out_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        float eps,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1,
                        uint16_t* out_bf16_dev = nullptr);

// Hyper-connection post-down SiLU: lo[i] = silu(lo[i] / hc).
bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err);

// Fused HC post-down SiLU + BF16 conversion: out_bf16[i] = bf16(silu(lo[i] / hc)).
bool gr_down_silu_to_bf16(const float* lo_dev,
                          uint16_t* out_bf16_dev,
                          uint32_t count,
                          uint32_t hc,
                          void* stream,
                          std::string& err);

// Hyper-connection gated mix (batched): mixed[b, d] = (1/hc) * sum_c xn[b, c, d] * sigmoid(gate[b, c, d]).
bool gr_pre_gated_mix(const float* xn_dev,
                      const float* gate_dev,
                      float* mixed_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Vectorized HC gated mix reading BF16 gate (halves hc.up output + mix input GDDR7 bandwidth!).
// If mixed_bf16_dev != nullptr, simultaneously emits BF16 copy in-register (eliminates separate F32->BF16 pass!).
bool gr_pre_gated_mix_bf16_gate(const float* xn_dev,
                                const uint16_t* gate_bf16_dev,
                                float* mixed_dev,
                                uint32_t hidden,
                                uint32_t hc,
                                void* stream,
                                std::string& err,
                                uint32_t batch = 1,
                                uint16_t* mixed_bf16_dev = nullptr);

// Phase 7C: Vectorized HC gated mix reading BOTH BF16 xn & BF16 gate (halves xn bandwidth & keeps tile L2-resident!).
// If mixed_bf16_dev != nullptr, simultaneously emits BF16 copy in-register (eliminates separate F32->BF16 pass!).
bool gr_pre_gated_mix_bf16_xn_gate(const uint16_t* xn_bf16_dev,
                                   const uint16_t* gate_bf16_dev,
                                   float* mixed_dev,
                                   uint32_t hidden,
                                   uint32_t hc,
                                   void* stream,
                                   std::string& err,
                                   uint32_t batch = 1,
                                   uint16_t* mixed_bf16_dev = nullptr);

// Phase 14C: Fused HC gated mix + optional streaming F32 / BF16 / rowwise FP8-E4M3 output (hidden==2048, hc==4).
// Any subset of (mixed_f32_dev, mixed_bf16_dev, mixed_fp8_dev+mixed_scales_dev) may be non-null; skips unneeded DRAM writes!
bool gr_pre_gated_mix_bf16_xn_gate_quant(const uint16_t* xn_bf16_dev,
                                         const uint16_t* gate_bf16_dev,
                                         float* mixed_f32_dev,
                                         uint16_t* mixed_bf16_dev,
                                         uint8_t* mixed_fp8_dev,
                                         float* mixed_scales_dev,
                                         uint32_t hidden,
                                         uint32_t hc,
                                         void* stream,
                                         std::string& err,
                                         uint32_t batch = 1);

// Phase 7C + 14C: Single-CTA-per-token fused HC prefill kernel (hidden==2048, hc==4):
//   - Optional post-residual update: R[b,c,d] += block_out[b,d] * (2 * sigmoid(prev_inject[b,c] / 4))
//   - Per-stream RMSNorm -> compact BF16 xn_bf16_out (4 MiB/256 tok, L2-resident!)
//   - Token-wide dynamic FP8-E4M3 quantization -> x_fp8_out + x_scales_out (for hc.down FP8 TC!)
//   - Optional fused block_inject[4, 8192] BF16 dot product -> next_inject_out (eliminates BF16 scratch + GEMM launch!)
//   - streaming_r=true uses ld.global.cs/st.global.cs on R & block_out to keep xn_bf16/x_fp8/weights L2-resident!
bool gr_rmsnorm_fp8_inject(float* R_dev,
                           const float* block_out_dev,
                           const float* prev_inject_dev,
                           const float* gamma_dev,
                           uint16_t* xn_bf16_out_dev,
                           uint8_t* x_fp8_out_dev,
                           float* x_scales_out_dev,
                           const uint16_t* block_inject_bf16_dev,
                           float* next_inject_out_dev,
                           uint32_t hidden,
                           uint32_t hc,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t batch,
                           bool streaming_r = false);

// Hyper-connection residual write (batched): R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc)).
bool gr_post_residual(float* R_dev,
                      const float* block_out_dev,
                      const float* inject_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Fused residual write + next per-stream RMSNorm (eliminates 79 launches & redundant R reads!):
//   R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc))
//   xn[b, c, d] = RMSNorm(R[b, c], eps) * next_gamma[c, d]
// If xn_bf16_out_dev != nullptr, simultaneously emits BF16 copy in-register!
// q8_* (hidden 2048): also writes xn's sm_61 Q6-GEMV int8 form (ops::sm61_q8q6_prequant_target) for the HC down read.
bool gr_post_residual_rmsnorm(float* R_dev,
                              const float* block_out_dev,
                              const float* inject_dev,
                              const float* next_gamma_dev,
                              float* xn_out_dev,
                              uint32_t hidden,
                              uint32_t hc,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch = 1,
                              uint16_t* xn_bf16_out_dev = nullptr,
                              uint8_t* q8_out_dev = nullptr,
                              int32_t* q8_sum16_dev = nullptr,
                              float* q8_sc_dev = nullptr);

// Dequantize 2048 FP8-E4M3 bytes * weight_scale -> FP32 [2048].
bool ple_dequant_fp8(const uint8_t* raw_fp8_dev,
                     float weight_scale,
                     float* out_f32_dev,
                     uint32_t count,
                     void* stream,
                     std::string& err);

// PLE signed-sqrt gate + broadcast:
//   s_c = (1/sqrt(H)) * dot(key[c], query[c])
//   g_c = sigmoid(sign(s_c) * sqrt(max(|s_c|, 1e-6)))
//   gated[c, d] = val[d] * g_c
bool ple_gate_broadcast(const float* key_dev,
                        const float* query_dev,
                        const float* val_dev,
                        float* gated_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1);

// Phase 8C: Fused PLE post-GEMM glue (replaces rmsnorm(key) + rmsnorm(query) + ple_gate_broadcast + rmsnorm(gated)):
//   Reads key_raw [batch, hc*H], R [batch, hc*H], val [batch, H] ONCE in registers and writes ONLY:
//     - norm_out_dev [batch, hc*H] (input to dilated conv1d)
//     - gate_scalars_dev [batch, hc] (per-stream scalar g_c for fused residual broadcast)
bool ple_norm_gate_conv_norm(const float* key_raw_dev,
                             const float* R_dev,
                             const float* val_dev,
                             const float* norm_key_dev,
                             const float* norm_query_dev,
                             const float* norm_conv_dev,
                             float* norm_out_dev,
                             float* gate_scalars_dev,
                             uint32_t hidden,
                             uint32_t hc,
                             float eps,
                             void* stream,
                             std::string& err,
                             uint32_t batch = 1);

// Phase 8C: Batched PLE dilated conv1d + gated val residual (eliminates 275 MB materialized `gated` buffer!).
bool ple_dilated_conv_residual_gated_window(float* hist_dev,
                                            const float* norm_dev,
                                            const float* conv_w_dev,
                                            const float* val_dev,
                                            const float* gate_scalars_dev,
                                            float* R_dev,
                                            uint32_t hidden,
                                            uint32_t hc,
                                            uint32_t batch,
                                            void* stream,
                                            std::string& err,
                                            bool write_hist = true,
                                            uint32_t branch_split = 0u,
                                            TreeSpecDesc tree = {});

// PLE dilated conv1d (kernel=4, dilation=3, 9-row history) + SiLU + in-place R residual + history shift.
// hist_dev layout: [hc_dim, 9] (channel-major, 9 oldest-to-newest normalized history slots).
bool ple_dilated_conv_residual(float* hist_dev,
                               const float* norm_dev,
                               const float* conv_w_dev,
                               const float* gated_dev,
                               float* R_dev,
                               uint32_t hc_dim,
                               void* stream,
                               std::string& err);

// Batched PLE dilated conv1d + residual across `batch` tokens in ONE launch (9-slot history held in registers!).
// If snap_base_dev != nullptr, writes post-step-t 9-slot history directly into
//   snap_base_dev + t * snap_stride_bytes + ple_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
bool ple_dilated_conv_residual_window(float* hist_dev,
                                      const float* norm_dev,
                                      const float* conv_w_dev,
                                      const float* gated_dev,
                                      float* R_dev,
                                      uint32_t hc_dim,
                                      uint32_t batch,
                                      void* stream,
                                      std::string& err,
                                      uint8_t* snap_base_dev = nullptr,
                                      uint64_t snap_stride_bytes = 0,
                                      uint64_t ple_small_off_bytes = 0,
                                      bool write_hist = true,
                                      uint32_t branch_split = 0u,
                                      TreeSpecDesc tree = {});

// Stage 4 R4: Commit `accepted` pre-conv norm rows into immutable PLE 9-slot history in 1 launch (~1 us).
// When path_packed != 0, commits rows (path_packed >> 8*t) & 0xFF; else branch_b_start or linear.
bool ple_commit_hist_window(float* hist_dev,
                            const float* verify_ple_norm_dev,
                            uint32_t accepted,
                            uint32_t hc_dim,
                            void* stream,
                            std::string& err,
                            uint32_t branch_b_start = 0u,
                            uint64_t path_packed = 0ull);

// GDN 4-tap causal conv1d + SiLU + 3-step history update.
// hist_dev layout: [channels, 3] (channel-major, oldest to newest).
bool gdn_conv_silu(float* hist_dev,
                   const float* qkv_in_dev,
                   const float* conv_w_dev,
                   float* qkv_out_dev,
                   uint32_t channels,
                   void* stream,
                   std::string& err);

// Batched GDN 4-tap causal conv1d + SiLU + 3-step history update across `batch` tokens in ONE launch.
// If snap_base_dev != nullptr, also writes post-step-t history directly into
//   snap_base_dev + t * snap_stride_bytes + conv_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist = true,
                          uint32_t branch_split = 0u,
                          TreeSpecDesc tree = {});

// 2D-parallel 4-tap causal conv1d + SiLU + 3-step history update for prefill (bit-exact with gdn_conv_silu_window).
// Requires qkv_in_dev != qkv_out_dev (falls back to gdn_conv_silu_window if in-place).
bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist = true);

// Phase 7C: 2D-parallel 4-tap causal conv1d + SiLU reading compact BF16 QKV super-tile (halves QKV DRAM traffic!).
bool gdn_conv_silu_prefill_par_bf16in(float* hist_dev,
                                      const uint16_t* qkv_in_bf16_dev,
                                      const float* conv_w_dev,
                                      float* qkv_out_dev,
                                      uint32_t batch,
                                      uint32_t channels,
                                      void* stream,
                                      std::string& err,
                                      bool write_hist = true);

// Phase 8B: 2D-parallel 4-tap causal conv1d + SiLU reading BF16 and emitting FP16 (halves post-conv QKV DRAM traffic!).
bool gdn_conv_silu_prefill_par_bf16in_f16out(float* hist_dev,
                                             const uint16_t* qkv_in_bf16_dev,
                                             const float* conv_w_dev,
                                             uint16_t* qkv_out_f16_dev,
                                             uint32_t batch,
                                             uint32_t channels,
                                             void* stream,
                                             std::string& err,
                                             bool write_hist = true);

// Stage 4 R4: Commit `accepted` pre-conv QKV rows into ALL 30 immutable GDN 3-slot conv histories in 1 launch (~3 us).
// When branch_b_start > 0, commits rows [0, branch_b_start .. branch_b_start + accepted - 2].
bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start = 0u,
                                     uint64_t path_packed = 0ull);

// GDN preprocess: L2-norm Q [h_k, d] and K [h_k, d], beta = sigmoid(beta), gate = softplus(alpha + dt_bias) * a_negexp.
bool gdn_preprocess(float* q_dev,
                    float* k_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* gate_out_dev,
                    float* beta_out_dev,
                    uint32_t h_k,
                    uint32_t h_v,
                    uint32_t head_dim,
                    float eps,
                    void* stream,
                    std::string& err);

// Batched GDN preprocess across `batch` tokens in ONE launch.
bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err);

// GDN recurrent state update (FP32 state [h_v, S, S] where S=128).
// Uses raw safetensors head pairing: qh = head / (h_v / h_k).
bool gdn_recurrent_step(float* state_dev,
                        const float* q_dev,
                        const float* k_dev,
                        const float* v_dev,
                        const float* gate_dev,
                        const float* beta_dev,
                        float* attn_out_dev,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err);

// Batched coalesced GDN recurrent window: 1 block/head (128x4 threads), keeps FP32 state [h_v, 128, 128]
// in registers with 100% coalesced 128B GDDR7 loads/stores across all `batch` tokens!
// qkv_dev: [batch, qkv_stride] (Q at +0, K at +key_dim, V at +2*key_dim), gate/beta: [batch, h_v].
// If out_dev == nullptr (rollback replay mode), skips writing attention outputs.
// If z_dev != nullptr && gamma_dev != nullptr, fuses RMSNorm(o) * gamma * sigmoid(z) directly into out_dev
// (supports in-place z_dev == out_dev!).
bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev = nullptr,
                          const float* gamma_dev = nullptr,
                          float eps = 1e-6f,
                          bool write_state = true,
                          float* raw_out_scratch_dev = nullptr,
                          uint32_t branch_split = 0u,
                          TreeSpecDesc tree = {});

// Phase 9B: Zero-barrier FP16 transposed GDN recurrent window (state [h_v, 128(dv), 128(dk)] stored as FP16,
// 64 B/quarter-warp coalesced uint2 loads/stores, ALL recurrence & branching math in FP32, 0 B extra SMEM for 2-slot FP16 tree!).
bool gdn_recurrent_window_f16(uint16_t* state_f16_dev,
                              const float* qkv_dev,
                              const float* gate_dev,
                              const float* beta_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t qkv_stride,
                              uint32_t key_dim,
                              uint32_t h_k,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              const float* z_dev = nullptr,
                              const float* gamma_dev = nullptr,
                              float eps = 1e-6f,
                              bool write_state = true,
                              float* raw_out_scratch_dev = nullptr,
                              uint32_t branch_split = 0u,
                              TreeSpecDesc tree = {},
                              uint8_t* q8_out = nullptr,      // EXTENSA_GDN_Q8_FUSE: Q6-GEMV int8 form of out_dev
                              int32_t* q8_sum16 = nullptr,
                              float* q8_sc = nullptr,
                              bool* q8_written = nullptr);   // set when the norm-gate kernel wrote q8_out

// Single-launch 4-CTA/head ReplaySSM deferred commit across ALL `num_gdn_layers` contiguous FP32 GDN states!
// Grid: (4 * h_v, num_gdn_layers) = 3,840 blocks of (32, 4) threads -> 100% coalesced 128B warp loads/stores,
// zero 26-SM wave tail, replaces 30 separate rollback launches + eliminates the 60 MiB verify GDN snapshot!
// When path_packed != 0, commits arbitrary tree rows; else branch_b_start or linear.
bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start = 0u,
                           uint64_t path_packed = 0ull);

// Phase 9B: Single-launch zero-barrier ReplaySSM deferred commit across ALL `num_gdn_layers` contiguous FP16
// transposed GDN states [num_gdn_layers, h_v, 128(dv), 128(dk)] with pure FP32 update math!
bool gdn_commit_all_layers_f16(uint16_t* state_base_f16_dev,
                               uint64_t state_layer_stride_halves,
                               const float* verify_qkv_dev,
                               const float* verify_gate_dev,
                               const float* verify_beta_dev,
                               uint32_t num_gdn_layers,
                               uint32_t max_window,
                               uint32_t accepted,
                               uint32_t qkv_stride,
                               uint32_t key_dim,
                               uint32_t h_k,
                               uint32_t h_v,
                               void* stream,
                               std::string& err,
                               uint32_t branch_b_start = 0u,
                               uint64_t path_packed = 0ull);

// B6 lossless VRAM reclamation (-15 MiB): recompute depthwise 1D conv_silu + K L2-norm inline
// from d_verify_gdn_conv_in_ + d_gdn_conv_hist_ + per-layer conv_w pointers on commit_stream_!
// Bit-exact with pre-computed verify_qkv_dev (eliminates d_verify_gdn_qkv_).
bool gdn_commit_all_layers_inline(float* state_base_dev,
                                  uint64_t state_layer_stride_floats,
                                  const float* verify_conv_in_dev,
                                  const float* conv_hist_base_dev,
                                  uint64_t conv_hist_layer_stride_floats,
                                  const float* const* conv_w_ptrs_dev,
                                  const float* verify_gate_dev,
                                  const float* verify_beta_dev,
                                  uint32_t num_gdn_layers,
                                  uint32_t max_window,
                                  uint32_t accepted,
                                  uint32_t qkv_stride,
                                  uint32_t key_dim,
                                  uint32_t h_k,
                                  uint32_t h_v,
                                  float eps,
                                  void* stream,
                                  std::string& err,
                                  uint32_t branch_b_start = 0u,
                                  uint64_t path_packed = 0ull);

bool gdn_commit_all_layers_f16_inline(uint16_t* state_base_f16_dev,
                                      uint64_t state_layer_stride_halves,
                                      const float* verify_conv_in_dev,
                                      const float* conv_hist_base_dev,
                                      uint64_t conv_hist_layer_stride_floats,
                                      const float* const* conv_w_ptrs_dev,
                                      const float* verify_gate_dev,
                                      const float* verify_beta_dev,
                                      uint32_t num_gdn_layers,
                                      uint32_t max_window,
                                      uint32_t accepted,
                                      uint32_t qkv_stride,
                                      uint32_t key_dim,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t branch_b_start = 0u,
                                      uint64_t path_packed = 0ull);

// GDN output RMSNorm (gamma WITHOUT +1) * sigmoid(z), batched across `batch` tokens.
bool gdn_out_norm_gate(const float* attn_dev,
                       const float* z_dev,
                       const float* gamma_dev,
                       float* out_dev,
                       uint32_t h_v,
                       uint32_t head_dim,
                       float eps,
                       void* stream,
                       std::string& err,
                       uint32_t batch = 1);

// Phase 7C: Fused GDN output RMSNorm * sigmoid(z) -> per-token FP8-E4M3 + scale (for gdn_out FP8 TC!).
// Eliminates writing + re-reading FP32 gated outputs (~8 GB DRAM traffic & 990 launches/8K prefill!).
bool gdn_out_norm_gate_to_fp8(const float* attn_dev,
                              const float* z_dev,
                              const float* gamma_dev,
                              uint8_t* dst_fp8_dev,
                              float* dst_scales_dev,
                              uint32_t h_v,
                              uint32_t head_dim,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch);

// Phase 7C: Same fused GDN output RMSNorm * sigmoid(z) -> FP8-E4M3 reading compact BF16 z (halves z DRAM traffic!).
bool gdn_out_norm_gate_bf16z_to_fp8(const float* attn_dev,
                                    const uint16_t* z_bf16_dev,
                                    const float* gamma_dev,
                                    uint8_t* dst_fp8_dev,
                                    float* dst_scales_dev,
                                    uint32_t h_v,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    uint32_t batch);

// Phase 8B: Fused GDN output RMSNorm * sigmoid(z) -> FP8-E4M3 reading compact FP16 attn & BF16 z!
bool gdn_out_norm_gate_f16in_bf16z_to_fp8(const uint16_t* attn_f16_dev,
                                          const uint16_t* z_bf16_dev,
                                          const float* gamma_dev,
                                          uint8_t* dst_fp8_dev,
                                          float* dst_scales_dev,
                                          uint32_t h_v,
                                          uint32_t head_dim,
                                          float eps,
                                          void* stream,
                                          std::string& err,
                                          uint32_t batch);

// Returns true when EXTENSA_GDN_WY_LEGACY=1 selects the legacy Chunk-64 BF16 WY prefill path.
bool gdn_wy_use_legacy();

// Required scratch buffer size (bytes, 256-byte aligned) for 2-pass WY GDN prefill.
// Phase 8B default (Chunk-32 Split-FP16): ~2.29 MiB @ batch=256, ~4.59 MiB @ batch=512 (h_v=32).
// Legacy (EXTENSA_GDN_WY_LEGACY=1, Chunk-64 BF16): ~9.00 MiB @ batch=256 (h_v=32).
// force_legacy: -1 = obey EXTENSA_GDN_WY_LEGACY, 0 = force Phase 8B v2, 1 = force legacy Chunk-64.
uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v = 32u, int force_legacy = -1);

// 2-Pass WY GDN prefill stage 1 (prep):
// Phase 8B default (Chunk-32 Split-FP16): Grid (h_k, n_chunks), computes QK/KK ONCE per key head with
// split-FP16 + 2x-rate GeForce f16 cross-term MMAs, solves 32x32 T=(I+A)^-1 in FP32, writes compact 8.96 KB
// per-(vh, chunk) WY records without materializing W/U/Q_scaled/K_scaled to DRAM!
// Legacy (EXTENSA_GDN_WY_LEGACY=1): Chunk-64 32x32 Schur-Complement BF16 prep.
bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err,
                 int force_legacy = -1);

// 2-Pass WY GDN prefill stage 2 (scan) for FP32 state_dev [h_v, 128(K), 128(V)]:
// Consumes `scratch_dev` produced by gdn_wy_prep, carries FP32 state in MMA accumulators across all chunks,
// and writes raw FP32 output [batch, h_v * 128].
// If out_dev == nullptr, skips writing output (state-only update); if write_state == false, leaves state_dev unmodified.
bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state = true,
                          int force_legacy = -1);

// Phase 9B + 8B: 2-Pass WY GDN prefill stage 2 (scan) for FP16 transposed state_f16_dev [h_v, 128(V), 128(K)]:
// Loads FP16 state into FP32 MMA accumulators, runs full FP32/Split-FP16 chunk scan, rounds once to FP16 on store!
bool gdn_wy_state_and_out_f16(uint16_t* state_f16_dev,
                              const void* scratch_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              bool write_state = true,
                              int force_legacy = -1);

// Phase 8B: FP16-QKV 2-Pass WY prep (reads FP16 post-conv qkv directly, halves QKV read traffic!).
bool gdn_wy_prep_f16in(const uint16_t* qkv_f16_dev,
                       const float* alpha_dev,
                       const float* beta_in_dev,
                       const float* dt_bias_dev,
                       const float* a_negexp_dev,
                       void* scratch_dev,
                       uint32_t batch,
                       uint32_t qkv_stride,
                       uint32_t key_dim,
                       uint32_t h_k,
                       uint32_t h_v,
                       float eps,
                       void* stream,
                       std::string& err);

// Phase 8B: FP16-QKV / FP16-out 2-Pass WY scan (supports both FP16 transposed state & FP32 fallback state!).
bool gdn_wy_state_and_out_f16io(void* state_dev,
                                bool state_is_fp16,
                                const void* scratch_dev,
                                uint16_t* out_f16_dev,
                                uint32_t batch,
                                uint32_t h_v,
                                void* stream,
                                std::string& err,
                                bool write_state = true);

// v0.8 Track D3: Unified FP16-QKV / FP16-out GDN WY prefill (dispatches Chunk-64 V4 when
// EXTENSA_GDN_WY_V4=1 on sm_120a, falling back cleanly to Chunk-32 V3 prep+state_and_out).
bool gdn_wy_prefill_f16io(void* state_dev,
                          bool state_is_fp16,
                          const uint16_t* qkv_f16_dev,
                          const float* alpha_dev,
                          const float* beta_in_dev,
                          const float* dt_bias_dev,
                          const float* a_negexp_dev,
                          void* scratch_dev,
                          uint16_t* out_f16_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          float eps,
                          void* stream,
                          std::string& err,
                          bool write_state = true);

// End-to-end 2-pass WY GDN prefill (FP32 state [h_v, 128(K), 128(V)]):
// gdn_wy_prep + gdn_wy_state_and_out + optional gdn_out_norm_gate.
bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev = nullptr,
                    const float* gamma_dev = nullptr,
                    float eps = 1e-6f,
                    bool write_state = true,
                    float* raw_out_scratch_dev = nullptr,
                    int force_legacy = -1);

// Phase 9B + 8B: End-to-end 2-pass WY GDN prefill for FP16 transposed state [h_v, 128(V), 128(K)].
bool gdn_wy_prefill_f16(uint16_t* state_f16_dev,
                        const float* qkv_dev,
                        const float* alpha_dev,
                        const float* beta_in_dev,
                        const float* dt_bias_dev,
                        const float* a_negexp_dev,
                        float* out_dev,
                        void* scratch_dev,
                        uint32_t batch,
                        uint32_t qkv_stride,
                        uint32_t key_dim,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err,
                        const float* z_dev = nullptr,
                        const float* gamma_dev = nullptr,
                        float eps = 1e-6f,
                        bool write_state = true,
                        float* raw_out_scratch_dev = nullptr,
                        int force_legacy = -1);

#ifdef __CUDACC__
#define EXTENSA_QSA_HD __host__ __device__
#else
#define EXTENSA_QSA_HD
#endif

// QSA KV cache + Indexer Layout (1,024 tokens per page across all 10 QSA layers):
//   Mode 0 (legacy INT8 + FP32 idx, default for standalone unit tests when q4_kv=false, idx_fp8=false):
//     K_i8:       1024 * 2 * 256       =   524,288 B  (off 0)
//     K_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 524,288)
//     V_i8:       1024 * 2 * 256       =   524,288 B  (off 540,672)
//     V_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 1,064,960)
//     idx_pooled: 256 * 128 * 4        =   131,072 B  (off 1,081,344)
//     Per-layer stride: 1,212,416 B; 10 QSA layers = 12,124,160 B (11.56 MiB <= 7 expert slots).
//   Mode 1 (INT8 KV + group-4 FP8-E4M3 + FP16 scale K_idx, engine default --kv-mode int8):
//     K_i8/K_sc/V_i8/V_sc identical; idx_fp8 = 256 * (128 + 2) = 33,280 B (off 1,081,344)
//     Per-layer stride: 1,114,624 B; 10 QSA layers = 11,146,240 B (10.63 MiB <= 7 expert slots).
//   Mode 2 (Sign-Magnitude Group-32 INT4 KV + FP8-E4M3 K_idx, --kv-mode int4):
//     K_i4:       1024 * 2 * 128       =   262,144 B  (off 0)
//     K_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 262,144)
//     V_i4:       1024 * 2 * 128       =   262,144 B  (off 294,912)
//     V_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 557,056)
//     idx_fp8:    256 * (128 + 2)      =    33,280 B  (off 589,824)
//     Per-layer stride: 623,104 B; 10 QSA layers = 6,231,040 B (5.94 MiB <= 4 expert slots!).
// When kv.pages == nullptr, QSA kernels fall back to legacy flat buffers (used by standalone unit tests).
struct QsaKvView {
    static constexpr uint32_t kPageShift = 10u;
    static constexpr uint32_t kPageTokens = 1u << kPageShift;       // 1,024 tokens / page
    static constexpr uint32_t kPageMask = kPageTokens - 1u;         // 1,023
    static constexpr uint32_t kPageIdxShift = kPageShift - 2u;      // 8 (256 pooled-k blocks / page)
    static constexpr uint32_t kPageIdxMask = (1u << kPageIdxShift) - 1u;
    // Legacy INT8 + FP32 pooled-k page layout
    static constexpr uint64_t kKDataOff = 0ull;
    static constexpr uint64_t kKScaleOff = 524288ull;
    static constexpr uint64_t kVDataOff = 540672ull;
    static constexpr uint64_t kVScaleOff = 1064960ull;
    static constexpr uint64_t kIdxPoolOff = 1081344ull;
    static constexpr uint64_t kLayerStride = 1212416ull;
    static constexpr uint64_t kPageBytes = 10ull * kLayerStride;    // 12,124,160 B
    static constexpr uint32_t kSlotsPerPage = 7u;                   // 7 * 1,769,728 = 12,388,096 B
    // Legacy Stage 6B FP32 VRAM pooled-k page layout (1.25 MiB/page; 4 pages <= 3 expert slots)
    static constexpr uint64_t kIdxLayerStride = 131072ull;          // 256 * 128 * 4 B
    static constexpr uint64_t kIdxPageBytes = 10ull * kIdxLayerStride;  // 1,310,720 B
    static constexpr uint32_t kIdxPagesPerChunk = 4u;
    static constexpr uint32_t kIdxSlotsPerChunk = 3u;
    // Compressed group-4 FP8-E4M3 + FP16 scale pooled-k layout (~0.32 MiB/1K page; 5 pages <= 1 expert slot!)
    static constexpr uint64_t kIdxFp8DataBytes = 32768ull;          // 256 * 128 B
    static constexpr uint64_t kIdxFp8ScaleOff = 32768ull;           // 256 * 2 B (FP16)
    static constexpr uint64_t kIdxFp8LayerStride = 33280ull;        // 32,768 + 512 B (256B aligned)
    static constexpr uint64_t kIdxFp8PageBytes = 10ull * kIdxFp8LayerStride;  // 332,800 B (~0.32 MiB)
    static constexpr uint32_t kIdxFp8PagesPerChunk = 5u;            // 5 * 332,800 = 1,664,000 B <= 1 expert slot!
    static constexpr uint32_t kIdxFp8SlotsPerChunk = 1u;
    // INT8 KV + compressed FP8 pooled-k layout (10.63 MiB/1K page <= 7 expert slots)
    static constexpr uint64_t kI8Fp8LayerStride = 1114624ull;       // 1,081,344 + 33,280 B (256B aligned)
    static constexpr uint64_t kI8Fp8PageBytes = 10ull * kI8Fp8LayerStride;    // 11,146,240 B
    // Sign-Magnitude Group-32 INT4 KV + compressed FP8 pooled-k layout (5.94 MiB/1K page <= 4 expert slots!)
    static constexpr uint64_t kQ4KDataOff = 0ull;
    static constexpr uint64_t kQ4KScaleOff = 262144ull;             // 1024 * 2 * 128 B
    static constexpr uint64_t kQ4VDataOff = 294912ull;              // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4VScaleOff = 557056ull;             // + 1024 * 2 * 128 B
    static constexpr uint64_t kQ4IdxPoolOff = 589824ull;            // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4LayerStride = 623104ull;           // 589,824 + 33,280 B (256B aligned)
    static constexpr uint64_t kQ4PageBytes = 10ull * kQ4LayerStride;// 6,231,040 B (5.94 MiB <= 4 expert slots!)
    static constexpr uint32_t kQ4SlotsPerPage = 4u;                 // 4 * 1,769,728 = 7,078,912 B
    // Tuning constants for 26 SMs (RTX 5060)
    static constexpr uint32_t kIdxSplits = 26u;
    static constexpr uint32_t kSparseSplits = 16u;
    static constexpr uint32_t kSplitStrideFloats = 258u;            // (m, l, o[256]) per (step, qh, split)

    EXTENSA_QSA_HD inline constexpr uint64_t layer_stride() const {
        return q4_kv ? kQ4LayerStride : (idx_fp8 ? kI8Fp8LayerStride : kLayerStride);
    }
    EXTENSA_QSA_HD inline constexpr uint64_t page_bytes() const {
        return q4_kv ? kQ4PageBytes : (idx_fp8 ? kI8Fp8PageBytes : kPageBytes);
    }
    EXTENSA_QSA_HD inline constexpr uint32_t slots_per_page() const {
        return q4_kv ? kQ4SlotsPerPage : kSlotsPerPage;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_pool_off() const {
        return q4_kv ? kQ4IdxPoolOff : kIdxPoolOff;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_layer_stride() const {
        return idx_fp8 ? kIdxFp8LayerStride : kIdxLayerStride;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_page_bytes() const {
        return idx_fp8 ? kIdxFp8PageBytes : kIdxPageBytes;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_pages_per_chunk() const {
        return idx_fp8 ? kIdxFp8PagesPerChunk : kIdxPagesPerChunk;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_slots_per_chunk() const {
        return idx_fp8 ? kIdxFp8SlotsPerChunk : kIdxSlotsPerChunk;
    }

    uint8_t* const* pages{nullptr};
    uint32_t layer_idx{0};
    uint8_t* const* idx_pages{nullptr};  // Non-null entry -> compact VRAM pooled-k page for spilled host KV page!
    bool q4_kv{false};                   // True -> Sign-Magnitude Group-32 INT4 KV (4 expert slots/1K page)
    bool idx_fp8{false};                 // True -> Group-4 FP8-E4M3 + FP16 scale K_idx (~0.32 MiB/1K page)
};
#undef EXTENSA_QSA_HD

// QSA prep: extract Q from q_full [h_q, 2, head_dim], RMSNorm Q & K, apply partial RoPE (n_rot=64),
// quantize K and V to lossless INT8 (scale per 64) and write into KV cache at slot `pos`.
bool qsa_prep_qkv_rope_i8(const float* q_full_dev,
                          const float* k_in_dev,
                          const float* v_in_dev,
                          const float* q_norm_dev,
                          const float* k_norm_dev,
                          float* q_out_dev,
                          int8_t* k_cache_i8_dev,
                          uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev,
                          uint16_t* v_scales_f16_dev,
                          int32_t pos,
                          uint32_t h_q,
                          uint32_t h_kv,
                          uint32_t head_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer key append: pools every 4 raw indexer keys [128] -> mean -> RMSNorm -> RoPE(4*b) -> pooled_k[b, 128].
bool qsa_indexer_append_k(const float* idx_k_raw_dev,
                          const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev,
                          float* idx_pooled_k_dev,
                          int32_t pos,
                          uint32_t idx_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer score & select top-K blocks when seq_len > budget (2048):
//   Normalizes idx_q [4, 128] + RoPE(pos), computes ReLU-sum block scores over all n_blocks = seq_len / 4,
//   selects top blocks + tail cells -> writes selected cell indices into out_cells_dev[0..n_selected-1].
bool qsa_indexer_select(const float* idx_q_raw_dev,
                        const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev,
                        float* block_scores_dev,
                        int32_t* out_cells_dev,
                        int32_t pos,
                        int32_t budget,
                        uint32_t idx_heads,
                        uint32_t idx_dim,
                        uint32_t n_rot,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        QsaKvView kv = {},
                        int32_t rope_delta = 0,
                        const int32_t* mrope_pos_3d_all_dev = nullptr,
                        void* par_radix_scratch_dev = nullptr);

// Exact causal GQA decode over INT8 KV cache + fused sigmoid output gate from q_full[h, 1, d].
// If selected_cells_dev == nullptr, attends to all cells [0, seq_len).
// Otherwise attends to the `n_selected` sparse cell indices in selected_cells_dev[0..n_selected-1].
bool qsa_gqa_decode_i8_gated(const float* q_dev,
                             const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev,
                             const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev,
                             const float* q_full_dev,
                             const int32_t* selected_cells_dev,
                             float* out_dev,
                             int32_t n_cells,
                             uint32_t h_q,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv = {},
                             float* split_scratch_dev = nullptr,
                             uint32_t split_scratch_floats = 0u);

// Batched QSA prep across `batch` tokens in ONE launch: writes q_out[t, h_q, head_dim] and appends K/V at base_pos+t.
bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev,
                                 const float* k_in_dev,
                                 const float* v_in_dev,
                                 const float* q_norm_dev,
                                 const float* k_norm_dev,
                                 float* q_out_dev,
                                 int8_t* k_cache_i8_dev,
                                 uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev,
                                 uint16_t* v_scales_f16_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t h_q,
                                 uint32_t h_kv,
                                 uint32_t head_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr,
                                 TreeSpecDesc tree = {},
                                 const int32_t* base_pos_dev = nullptr);

// Phase 8A: Prefill QSA prep reading compact BF16 q_full [batch, h_q, 2, head_dim], emitting pre-quantized
// FP8-E4M3 Q [batch, h_q, head_dim] + per-head FP32 scales [batch, h_q] and writing INT4/INT8 K/V cache!
bool qsa_prep_qkv_rope_bf16q_fp8_window(const uint16_t* q_full_bf16_dev,
                                        const float* k_in_dev,
                                        const float* v_in_dev,
                                        const float* q_norm_dev,
                                        const float* k_norm_dev,
                                        uint8_t* q_fp8_out_dev,
                                        float* q_sc_out_dev,
                                        int8_t* k_cache_i8_dev,
                                        uint16_t* k_scales_f16_dev,
                                        int8_t* v_cache_i8_dev,
                                        uint16_t* v_scales_f16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        uint32_t n_rot,
                                        float eps,
                                        double rope_theta,
                                        void* stream,
                                        std::string& err,
                                        QsaKvView kv = {},
                                        int32_t rope_delta = 0,
                                        const int32_t* mrope_pos_3d_all_dev = nullptr);

// Batched QSA MQA Indexer key append across `batch` tokens in ONE launch (+ inline verify idx_tail snapshot!).
// When branch_split > 0, only tokens [0..branch_split-1] write into pooled_k/tail during verify, while
// optional `save_k_raw_dev [batch, idx_dim]` stores raw keys so a winning Branch B commits cleanly!
bool qsa_indexer_append_k_window(const float* idx_qk_dev,
                                 uint32_t idx_qk_stride,
                                 uint32_t idx_k_off,
                                 const float* idx_k_ln_dev,
                                 float* idx_tail_3x128_dev,
                                 float* idx_pooled_k_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t idx_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes,
                                 uint64_t idx_tail_small_off_bytes,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 float* save_k_raw_dev = nullptr,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr,
                                 TreeSpecDesc tree = {},
                                 uint64_t path_packed = 0ull,
                                 const int32_t* base_pos_dev = nullptr);

// Compact winning Branch B or arbitrary tree path (`path_packed`) INT8/INT4 K/V + scales in-place (dst <= src always!).
bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv = {},
                             uint64_t path_packed = 0ull);

// Batched QSA MQA Indexer score & select top-K blocks across `batch` tokens in ONE launch!
// For each token t in [0..batch-1] with cur_pos = base_pos + t: if cur_pos + 1 > budget,
// writes exact selected cell indices into out_cells_batch[t * budget ..].
bool qsa_indexer_select_window(const float* idx_qk_batch_dev,
                               uint32_t idx_qk_stride,
                               const float* idx_q_ln_dev,
                               const float* idx_pooled_k_dev,
                               float* block_scores_batch_dev,
                               uint32_t scores_stride,
                               int32_t* out_cells_batch_dev,
                               int32_t base_pos,
                               uint32_t batch,
                               int32_t budget,
                               uint32_t idx_heads,
                               uint32_t idx_dim,
                               uint32_t n_rot,
                               float eps,
                               double rope_theta,
                               void* stream,
                               std::string& err,
                               QsaKvView kv = {},
                               uint32_t branch_split = 0u,
                               int32_t rope_delta = 0,
                               const int32_t* mrope_pos_3d_all_dev = nullptr,
                               bool scores_full_batch = false,
                               bool compact_blocks = false,
                               void* par_radix_scratch_dev = nullptr,
                               TreeSpecDesc tree = {},
                               const int32_t* base_pos_dev = nullptr);

// Phase 8A: Split FP8-TC 16x64 batched indexer scorer & fast warp-aggregated radix top-k for prefill subprofiling
// and compact block-base output (budget >> 2 int32s/token instead of expanded budget cell indices).
bool qsa_indexer_score_fp8_prefill(const float* idx_qk_batch_dev,
                                   uint32_t idx_qk_stride,
                                   const float* idx_q_ln_dev,
                                   float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t idx_heads,
                                   uint32_t idx_dim,
                                   uint32_t n_rot,
                                   float eps,
                                   double rope_theta,
                                   void* stream,
                                   std::string& err,
                                   QsaKvView kv,
                                   int32_t rope_delta = 0,
                                   const int32_t* mrope_pos_3d_all_dev = nullptr);

// Phase 13B: Scratch bytes needed by multi-CTA parallel radix top-k for up to `max_rows` (<= 8) rows (~70 KiB for 8 rows).
inline constexpr size_t qsa_radix_par_scratch_bytes(uint32_t max_rows) {
    return static_cast<size_t>(max_rows) * 8960ull;
}

bool qsa_indexer_topk_prefill(const float* block_scores_batch_dev,
                              uint32_t scores_stride,
                              int32_t* out_batch_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              int32_t budget,
                              bool compact_blocks,
                              void* stream,
                              std::string& err,
                              void* par_radix_scratch_dev = nullptr);

// Phase 13B: Direct radix top-k entry point for bit-exact parity & standalone speedup verification.
bool qsa_indexer_radix_topk_window(const float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t* out_batch_dev,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t branch_split,
                                   bool compact_blocks,
                                   bool force_parallel,
                                   void* par_radix_scratch_dev,
                                   void* stream,
                                   std::string& err);

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid output gate across `batch` tokens.
// Supports both dense (selected_cells_batch == nullptr or seq_len <= budget) and sparse (seq_len > budget)!
bool qsa_gqa_decode_i8_gated_window(const float* q_dev,
                                    const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev,
                                    const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev,
                                    const float* q_full_dev,
                                    float* out_dev,
                                    int32_t base_pos,
                                    uint32_t batch,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    uint32_t head_dim,
                                    void* stream,
                                    std::string& err,
                                    const int32_t* selected_cells_batch = nullptr,
                                    int32_t budget = 0,
                                    QsaKvView kv = {},
                                    float* split_scratch_dev = nullptr,
                                    uint32_t branch_split = 0u,
                                    uint32_t split_scratch_floats = 0u,
                                    TreeSpecDesc tree = {},
                                    const int32_t* base_pos_dev = nullptr);

// Phase 8A: Prefill INT4-KV FP8-TC attention reading pre-quantized FP8 Q + compact BF16 gate + optional compact
// block list (stride budget >> 2), writing BF16 gated output directly (4Q/CTA dense, pipelined 2Q/CTA sparse).
bool qsa_prefill_i4_tc_fp8q_bf16_window(const uint8_t* q_fp8_dev,
                                        const float* q_sc_dev,
                                        const int8_t* k_cache_i8_dev,
                                        const uint16_t* k_scales_f16_dev,
                                        const int8_t* v_cache_i8_dev,
                                        const uint16_t* v_scales_f16_dev,
                                        const uint16_t* q_full_bf16_dev,
                                        uint16_t* out_bf16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* selected_blocks_batch,
                                        int32_t budget,
                                        QsaKvView kv,
                                        bool compact_blocks = true);

// Wave 2 runtime toggles (both default 1; override <0 = env/default, 0 = off, >0 = on):
bool fuse_router_hc_enabled();
void fuse_router_hc_set_override(int mode);

bool gdn_fuse_tail_norm_enabled();
void gdn_fuse_tail_norm_set_override(int mode);

// Wave 2 Deliverable 3: Low-register (REG <= 48) sister-op fusion executed 40x/round at the MLP boundary:
// Fuses router top-8 (+ optional GPU-hit route planner) + shared_expert_gate BF16 dot product +
// optional interleaved Q8_16 activation quantizer + optional FP16 activation pre-convert in ONE launch!
// Eliminates -40 to -120 kernel launches/round with 0 MiB extra VRAM and single read of `mixed_dev`.
// Supports 1 <= batch <= 8, hidden == 2048. Any optional output group may be nullptr to skip that sub-op.
bool moe_router_top8_gate_q8_plan_batch(const float* router_logits_dev,
                                        const float* mixed_dev,
                                        const uint16_t* shared_expert_gate_bf16_dev,
                                        int32_t* router_ids_dev,
                                        float* router_weights_dev,
                                        float* shared_gate_scalar_dev,
                                        uint32_t hidden,
                                        uint32_t batch,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* layer_expert_to_slot_dev = nullptr,
                                        const uint8_t* cache_base_dev = nullptr,
                                        uint64_t slot_bytes = 0ull,
                                        const uint8_t** out_unique_slots_dev = nullptr,
                                        uint32_t* out_unique_off_dev = nullptr,
                                        uint32_t* out_unique_cnt_dev = nullptr,
                                        uint32_t* out_pair_tok_dev = nullptr,
                                        float* out_pair_w_dev = nullptr,
                                        uint32_t* out_num_unique_hits_dev = nullptr,
                                        int8_t* q_even_dev = nullptr,
                                        int8_t* q_odd_dev = nullptr,
                                        int32_t* bias12_dev = nullptr,
                                        float* q8_scales_dev = nullptr,
                                        uint16_t* out_mixed_f16_dev = nullptr);

// Wave 2 Deliverable 3 (HC sister-op): Fused post-residual + per-stream RMSNorm + inline HC block_inject
// [4, 8192] BF16 dot product (REG <= 48, 0 MiB extra VRAM, reads R & writes xn ONCE while computing next_inject
// directly from registers — eliminates block_inject tail CTAs and re-reading 8192 floats of xn!).
bool gr_post_residual_rmsnorm_inject(float* R_dev,
                                     const float* block_out_dev,
                                     const float* prev_inject_dev,
                                     const float* next_gamma_dev,
                                     float* xn_out_dev,
                                     const uint16_t* next_block_inject_bf16_dev,
                                     float* next_inject_out_dev,
                                     uint32_t hidden,
                                     uint32_t hc,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     uint32_t batch = 1);

// MoE router (batched across `batch` tokens): softmax over 256 logits, top-8, renormalized to sum to 1.
bool moe_router_top8(const float* logits_dev,
                     int32_t* ids_dev,
                     float* weights_dev,
                     void* stream,
                     std::string& err,
                     uint32_t batch = 1);

// Stage 5B: Device-side MoE GPU-hit route planner (1 CTA x 256 threads, ~2 us, ZERO host sync!).
// Reads router_ids[batch, 8], router_weights[batch, 8], and layer_expert_to_slot[256] directly in VRAM,
// and populates grouped GPU hit metadata + *out_num_unique_hits_dev so nvfp4_experts_batch_grouped
// launches immediately behind shared_expert with zero ev_router_ host round-trip!
bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err);

// Shared expert SwiGLU: inter[i] = silu(gate[i]) * up[i].
bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n, void* stream, std::string& err);

// Phase 14C: Fused SwiGLU + rowwise dynamic FP8-E4M3 quantization (eliminates intermediate F32 write+read!).
bool swiglu_quantize_f32_to_fp8_rowwise(const float* gate_dev,
                                        const float* up_dev,
                                        uint8_t* dst_fp8_dev,
                                        float* dst_row_scales_dev,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err);

// Combine GPU routed output (optional if has_gpu_hits=false), CPU routed output (optional if cpu_out_dev=nullptr),
// and sigmoid(shared_gate[0]) * shared_out[d] into routed_out_dev[d].
bool add_gated_shared(float* routed_out_dev,
                      const float* shared_out_dev,
                      const float* shared_gate_scalar_dev,
                      uint32_t hidden,
                      void* stream,
                      std::string& err,
                      const float* cpu_out_dev = nullptr,
                      bool has_gpu_hits = true);

// Batched combine GPU hits + CPU misses + gated shared expert across `batch` tokens in ONE launch!
bool add_gated_shared_batch(float* routed_out_dev,
                            const float* shared_out_dev,
                            const float* shared_gate_scalars_dev,
                            const float* cpu_out_dev,
                            uint32_t has_gpu_mask,
                            uint32_t has_cpu_mask,
                            uint32_t hidden,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// Batched combine GPU hits + FP16 CPU misses + gated shared expert (halves hybrid CPU->GPU PCIe traffic!).
bool add_gated_shared_batch_f16_cpu(float* routed_out_dev,
                                    const float* shared_out_dev,
                                    const float* shared_gate_scalars_dev,
                                    const uint16_t* cpu_out_f16_dev,
                                    uint32_t has_gpu_mask,
                                    uint32_t has_cpu_mask,
                                    uint32_t hidden,
                                    uint32_t batch,
                                    void* stream,
                                    std::string& err);

// B7: On-GPU interleaved Q8_16 activation quantizer (matches cpu_nvfp4 quantize_split_q8_16_interleaved bit-for-bit).
// Shrinks hybrid CPU MoE activation D2H by 2.67x and deletes CPU x_quant + xq_done_ barrier.
bool quantize_f32_to_q8_16_interleaved(const float* x_dev,
                                       int8_t* q_even_dev,
                                       int8_t* q_odd_dev,
                                       int32_t* bias12_dev,
                                       float* scales_dev,
                                       uint32_t hidden,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err);

// Fast GPU argmax over vocab logits -> single int32_t token ID on device.
bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err);

// Multi-CTA batched GPU argmax over `batch` rows of `vocab` logits (64 tiles/row across all SMs).
// `scratch_dev` needs >= batch * 64 * 8 bytes (e.g., 4 KB for batch=8).
bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err);

// Multi-CTA batched GPU top-K extraction (top_k <= 64, 64 tiles/row, warp ballot-filtered bitonic merge).
// Eliminates 8 MB pageable logits D2H + CPU nth_element on sampled (temp > 0) decode!
// `scratch_dev` needs >= batch * 64 * 64 * 8 bytes (256 KB for batch=8).
bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err);

// SPEC-09 §3.2: On-GPU exact sequential-equivalent repetition penalty across `batch` verify rows!
// `pen_ids_dev[0..n_pen-1]` must contain UNIQUE token IDs in [0, vocab); `pen_counts_dev[i]` is the base occurrence
// count in recent_tokens (may be 0 for tokens appearing only in `draft_ids_dev`).
// For row r in [0..batch-1], adds occurrences in `draft_ids_dev[0..min(r, n_draft)-1]` and applies `/ rp` or `* rp`
// that many times, bit-exact with sequential host penalty application.
bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err);

struct alignas(16) VerifyAcceptResult {
    uint32_t matched_drafts{0};
    uint32_t accepted{1};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0};

    // Track C1/C2: On-GPU tree verify winning path (zero 2nd D2H / zero 2nd sync!)
    uint32_t win_branch{0};        // 0 = primary/linear branch, 1 = non-linear tree/Branch-B path
    uint32_t win_leaf{0};          // winning node index in [0..n_nodes-1]
    uint64_t win_path_packed{0};   // byte k = physical row of depth k (0 if strictly linear [0..accepted-1])
    int32_t win_tokens[8]{};       // accepted draft tokens along winning path [0..matched_drafts-1]

    // Track B1: Dual-stratum 7-warp counterfactual overlap telemetry for both p=0 and p>=1
    float pos0_entropy{0.0f};
    float pos1_entropy{0.0f};
    uint32_t has_ov_grid{0};
    uint32_t has_ov_grid_p1{0};
    float ov_grid[7]{};            // beta in {0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15} at p=0
    float ov_grid_p1[7]{};         // beta in {0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15} at p>=1

    // Track C2: Stochastic ReAnchor rejected-row top-8 target distribution p_rej
    int32_t rej_tok{-1};
    uint32_t rej_count{0};
    int32_t rej_top_ids[8]{};
    float rej_top_probs[8]{};

    // EXTENSA_SPEC_TRACE only (set_verify_slot_ratio_capture): per linear slot j, min(1, p(d_j) / q(d_j)) of the
    // drafted token under the target / draft distributions; -1 when not captured (tree rounds, greedy, capture off).
    float slot_ratio[8]{};
};
static_assert(sizeof(VerifyAcceptResult) <= 256u, "VerifyAcceptResult must fit in 256-byte pinned slot");

// Stage 2 + Track B1/C1/C2 On-GPU Exact Stochastic Verification:
// Supports linear (Token-Level Leviathan-Chen OR Sun et al. Block Verification) AND arbitrary V<=8 multi-branch
// trees (Sequoia without-replacement residual cascade + SpecTr-GBV Traversal Verification), plus 7-warp parallel
// counterfactual overlap telemetry (p=0 & p>=1) and stochastic ReAnchor p_rej capture in ONE CTA launch & ONE D2H!
bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const extensa::models::qwen4_moe::DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err,
                                    TreeSpecDesc tree = {});

// Unit-test helper: evaluate device philox_u01 across N (seed, pos, purpose) tuples.
bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
