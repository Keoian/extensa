#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// y[rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[cols]
// Requires cols % 16 == 0.
bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);

// Batched weight-reuse FP8 GEMV for 1 <= batch <= 8:
//   y[b, rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[b, cols]
// Reads W_fp8 ONCE across all `batch` vectors (no BF16 dequant buffer, ~4x faster than cuBLAS at B<=8).
bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err);

// Block-32 OCP MXFP8 GEMV (FP8-E4M3 weights + UE8M0 scale per 32 contiguous K elements, FP32 activations):
//   y[b, rows] = (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32])) @ x[b, cols]
// Requires cols % 32 == 0. Supports dense_bf16 fallback (w.bf16_ref != nullptr).
bool gemv_mxfp8(const MxFp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_mxfp8_batch(const MxFp8Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// NVFP4 (Four-over-Six, group=16) single-token & batched Blackwell TC GEMV:
//   y[b, rows] = (e2m1(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);
// ys[m] = ws[m] @ x for n <= 6 matrices of the same cols. Same outputs as n gemv_nvfp4_batch calls; on sm_61 one
// shared quantization of x and one launch when the shapes allow it (EXTENSA_NVFP4_MULTI=0: one call per matrix).
bool gemv_nvfp4_multi_batch(const Nvfp4Matrix* const* ws,
                            float* const* ys,
                            uint32_t n,
                            const float* x_dev,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// Fused NVFP4 (4/6) Gate + Up + SwiGLU for 1 <= batch (DFlash2 MLP: eliminates 10 launches + 3.84 MB traffic/round):
//   out[b, r] = silu(W_gate[r] @ x[b]) * (W_up[r] @ x[b])
bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8 scales, per-row F32 scale) Blackwell TC GEMV:
//   y[b, rows] = (q6(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev = nullptr);

// Fused multi-projection GDN input decode GEMV (1 launch instead of 3 -> -60 launches/round!):
//   y_qkv = w_qkv @ x,  y_z = w_z @ x,  y_a = w_in_a_bf16 @ x,  y_b = w_in_b_bf16 @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all Q6 CTAs.
bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// Fused multi-projection QSA input decode GEMV (1 launch instead of 4 -> -30 launches/round!):
//   y_q = w_q @ x,  y_k = w_k @ x,  y_v = w_v @ x,  y_idx = w_idx @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all 616 CTAs.
bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// CUDA-Graph-safe indirect-row batched Q6_32 GEMV for dynamic draft-head supplements:
//   y[b * max_rows + r] = W_q6[row_ids_dev[r], :] @ x[b, :]  for r < min(max_rows, *n_rows_dev).
bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

// Zero-loop 16-rows/CTA fused Q6_32 lm_head + exact argmax (1 <= batch <= 8, 16x less DRAM traffic than FP32 logits!).
// `scratch_dev` needs >= ceil(rows / 16) * batch * 8 bytes (~970 KB for 248K vocab, batch=8).
bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err);

// Persistent 104-CTA fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64, zero logits round-trip!).
// `scratch_dev` needs >= batch * cols * 2 + 104 * batch * top_k * 8 bytes (~458 KB for batch=8, top_k=64, cols=2048).
bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err);

// Zero-extra-VRAM split-plane Q6_32 bit-plane layout for Phase 9A bit-exact screened lm_head:
// Repacks Q6Matrix.blocks IN-PLACE from Q6Block1024Pod (800 B/blk) into two contiguous planes (same 800 B/blk!):
//   Plane 0 (68% of bytes): rows * (cols/1024) * 544 B = {hi4[64] (bits 5..2), gs[32]}
//   Plane 1 (32% of bytes): rows * (cols/1024) * 256 B = {lo2_pair[32] (bits 1..0)}
// Idempotent; no-op on sm_61 or bf16_ref. All gemv_q6* functions transparently dispatch bit-plane matrices.
bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err);
bool q6_is_bitplane(const Q6Matrix& w);
bool q6_is_bitplane_hi4(const Q6Matrix& w);
bool q6_is_bitplane_hi3(const Q6Matrix& w);
void q6_unregister_bitplane(const void* blocks_ptr);
void q6_clear_bitplane_registry();

// Runtime toggle for Phase 9A bit-exact screened lm_head (EXTENSA_SCREENED_LMHEAD=1/0, default 1 for greedy T==0).
bool screened_lmhead_enabled();
// Runtime toggle for screened lm_head on T>0 top-K (EXTENSA_SCREENED_LMHEAD_TOPK=1/0, default 0: unscreened wins at T>0).
bool screened_lmhead_topk_enabled();

// Runtime toggle for D5b exact ||r||_2 Cauchy-Schwarz 3-bit (hi3+gs / lo3) screened lm_head
// (EXTENSA_LMHEAD_R2=1/0, default 1). Override: <0 = env/default, 0 = legacy hi4, >0 = hi3 + R_err.
bool lmhead_r2_enabled();
void lmhead_r2_set_override(int mode);

// Runtime toggle for D5a wave-matched 1-launch fused decode HC + FP8-TC + PDL
// (EXTENSA_HC_1LAUNCH=1/0, default 0). Override: <0 = env/default, 0 = 2-launch, >0 = 1-launch.
bool hc_1launch_enabled();
void hc_1launch_set_override(int mode);

// Runtime toggles for Phase 2 Blackwell sm_120a dense/MoE/lm_head optimizations (all default 1 on sm_120a):
bool lmhead_lo2_inc_enabled();
void lmhead_lo2_inc_set_override(int mode);

bool hc_up_fp8tc_enabled();
void hc_up_fp8tc_set_override(int mode);

bool stream_hints_enabled();
void stream_hints_set_override(int mode);

bool q6_fuse_inputs_enabled();
void q6_fuse_inputs_set_override(int mode);

bool pdl_v2_enabled();
void pdl_v2_set_override(int mode);

// Wave 2 runtime toggles (all default 1; override <0 = env/default, 0 = off, >0 = on):
bool redux_f32_enabled();
void redux_f32_set_override(int mode);

bool lmhead_cluster_enabled();
void lmhead_cluster_set_override(int mode);

bool hc_wave_align_enabled();
void hc_wave_align_set_override(int mode);

// Device-side verification & micro-benchmark helper for Blackwell REDUX.MAX vs shfl_xor.
// Computes warp max and warp max-abs for `num_warps` warps of 32 floats each.
bool redux_f32_reduce_warps(const float* in_dev,
                            float* out_max_dev,
                            float* out_max_abs_dev,
                            uint32_t num_warps,
                            bool use_redux,
                            void* stream,
                            std::string& err);

// =============================================================================
// Wave 2: 2-Stage Exact Clustered Cauchy-Schwarz lm_head + SpecVocab Draft Index
// =============================================================================
// Partitions V vocab rows into C clusters (default C=4096, ~60 rows/cluster):
//   - centroids_q8_dev:     [C, H] INT8 quantized centroids (~8.0 MiB for C=4096, H=2048!)
//   - centroid_scales_dev:  [C] FP32 per-centroid scale (c_k[j] = q8[k,j] * scale[k])
//   - radii_dev:            [C] FP32 provable Cauchy-Schwarz residual L2 radius
//                           r_k >= max_{i in C_k} ||dequant(w_i) - c_k||_2 (bumped for IEEE-754 safety!)
//   - cluster_offsets_dev:  [C + 1] uint32 cluster boundaries in clustered row order [0..V]
//   - perm_to_vocab_dev:    [V] int32 clustered-row-index -> original vocab token ID
//   - q6_permuted:          when true, Q6Matrix rows have been permuted in-place into cluster order
//                           (0 B extra VRAM, 100% sequential 128-byte coalesced GDDR7 reads!).
//                           when false, Q6Matrix stays untouched in original vocab order (clean fallback).
struct Q6LmHeadClusterIndex {
    int8_t* centroids_q8_dev{nullptr};
    float* centroid_scales_dev{nullptr};
    float* radii_dev{nullptr};
    uint32_t* cluster_offsets_dev{nullptr};
    int32_t* perm_to_vocab_dev{nullptr};
    uint32_t rows{0};
    uint32_t cols{0};
    uint32_t num_clusters{0};
    uint64_t weight_fingerprint{0};
    bool q6_permuted{false};

    bool valid() const {
        return centroids_q8_dev != nullptr && centroid_scales_dev != nullptr &&
               radii_dev != nullptr && cluster_offsets_dev != nullptr &&
               perm_to_vocab_dev != nullptr && rows > 0u && cols > 0u && num_clusters > 0u;
    }

    uint64_t vram_bytes() const {
        if (!valid()) return 0ull;
        return static_cast<uint64_t>(num_clusters) * cols +
               static_cast<uint64_t>(num_clusters) * 2ull * sizeof(float) +
               static_cast<uint64_t>(num_clusters + 1u) * sizeof(uint32_t) +
               static_cast<uint64_t>(rows) * sizeof(int32_t);
    }
};

// Build clustered Cauchy-Schwarz index for a Q6_32 lm_head matrix (fast 2-level GPU L2 k-means + exact L2 radii).
// If `permute_inplace` is true, also permutes `w.blocks` and `w.row_scales` in-place into cluster order (0 B extra VRAM).
bool q6_lmhead_cluster_build(Q6Matrix& w,
                             uint32_t num_clusters,
                             Q6LmHeadClusterIndex& out,
                             void* stream,
                             std::string& err,
                             bool permute_inplace = false);

// Permute a Q6Matrix in-place to match a loaded/built Q6LmHeadClusterIndex (sets idx.q6_permuted = true).
bool q6_lmhead_cluster_permute_inplace(Q6Matrix& w,
                                       Q6LmHeadClusterIndex& idx,
                                       void* stream,
                                       std::string& err);

// Persist / load compact binary cache (e.g. lmhead_cs4096.bin, ~9 MiB on disk).
// Note: loaded index has q6_permuted=false until q6_lmhead_cluster_permute_inplace() is called if desired.
bool q6_lmhead_cluster_save(const Q6LmHeadClusterIndex& idx, const std::string& path, std::string& err);
bool q6_lmhead_cluster_load(const std::string& path, Q6LmHeadClusterIndex& out, std::string& err);
void q6_lmhead_cluster_free(Q6LmHeadClusterIndex& idx);

// Scratch bytes required for clustered exact top-K or SpecVocab draft top-K (< 1.5 MiB for V=248K, C=4096, B=8, K=64).
uint64_t gemv_q6_lmhead_cluster_scratch_bytes(uint32_t rows,
                                              uint32_t cols,
                                              uint32_t num_clusters,
                                              uint32_t max_batch,
                                              uint32_t max_top_k = 64u);

// 2-Stage Exact Clustered Cauchy-Schwarz Q6_32 lm_head top-K (1 <= batch <= 8, 1 <= top_k <= 64):
// 100% bit-exact (0-ULP, 0 rank/logit diffs, exact lowest-vocab-ID tie-break) vs full gemv_q6_lmhead_topk_batch!
// Automatically falls back to unscreened persistent Q6 when EXTENSA_LMHEAD_CLUSTER=0 or surviving clusters > 55%.
// Optional `out_eval_clusters_dev` receives the uint32 count of evaluated clusters (seed + surviving) for telemetry.
bool gemv_q6_lmhead_clustered_topk_batch(const Q6Matrix& w,
                                         const Q6LmHeadClusterIndex& idx,
                                         const float* x_dev,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         void* scratch_dev,
                                         int32_t* out_ids_dev,
                                         float* out_vals_dev,
                                         void* stream,
                                         std::string& err,
                                         uint32_t* out_eval_clusters_dev = nullptr);

// SpecVocab Draft Cluster Pruning API (reuses the EXACT same Q6LmHeadClusterIndex, 0 B extra VRAM!):
// Scores ONLY the top `keep_ratio` clusters (default 0.15 -> ~614 clusters / ~37K rows) for DFlash2 draft lm_head.
// 100% lossless in speculative decoding because the 35B target verifies every draft token!
bool gemv_q6_draft_specvocab_topk_batch(const Q6Matrix& w,
                                        const Q6LmHeadClusterIndex& idx,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        float keep_ratio = 0.15f,
                                        uint32_t* out_eval_clusters_dev = nullptr);

// Device-side bit-exactness check comparing full-rate QMMA.SF (kind::mxf8f6f4 unit scale) vs legacy QMMA.
bool qmmsf_bitexact_check(float* max_abs_diff_out, void* stream, std::string& err);

// Scratch bytes required for bit-exact screened Q6_32 lm_head argmax or top-K (chunked at min(max_batch, 8)).
uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows,
                                             uint32_t cols,
                                             uint32_t max_batch,
                                             uint32_t max_top_k = 64u);

// Bit-exact screened Q6_32 lm_head argmax (any batch >= 1, chunked in <=8 slices):
// Pass 1 reads ONLY Plane 0 (hi4 + gs = 68% of bytes) to compute provable intervals [c - m, c + m];
// Pass 2 runs exact 4-warp Split-K FP16 TC dot products ONLY on surviving rows (ub >= thr).
// Produces 100% bit-exact argmax vs full gemv_q6_lmhead_argmax_batch!
bool gemv_q6_lmhead_screened_argmax_batch(const Q6Matrix& w,
                                          const float* x_dev,
                                          uint32_t batch,
                                          void* scratch_dev,
                                          int32_t* out_ids_dev,
                                          void* stream,
                                          std::string& err,
                                          uint32_t* out_survivors_dev = nullptr);

// Bit-exact screened Q6_32 lm_head top-K (any batch >= 1, 1 <= top_k <= 64):
// Produces 100% bit-exact top-K (ids, vals) vs full gemv_q6_lmhead_topk_batch!
bool gemv_q6_lmhead_screened_topk_batch(const Q6Matrix& w,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        uint32_t* out_survivors_dev = nullptr);

// 2-bit screened exact-FP8-rescored lm_head operations (for 248K vocab in ~0.45 ms!):
// Scratch buffer size needed in bytes for up to `max_batch <= 8` tokens.
uint64_t lm_head_screen_scratch_bytes(uint32_t max_batch, uint32_t cols);

// Greedy argmax over all vocab rows: 2-bit __dp4a screen -> 512 strided candidates -> exact FP8 rescore -> argmax!
bool lm_head_screen_argmax_batch(const Screen2BitMatrix& screen,
                                 const Fp8Matrix& exact_fp8,
                                 const float* x_dev,
                                 uint32_t batch,
                                 int32_t* out_ids_dev,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err);

// Top-K log-probabilities over all vocab rows (for DFlash2):
// 2-bit __dp4a screen -> 1024 strided candidates -> exact FP8 rescore -> exact top-K (id, log_prob)!
bool lm_head_screen_topk_logprobs_batch(const Screen2BitMatrix& screen,
                                        const Fp8Matrix& exact_fp8,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        int32_t* out_ids_dev,
                                        float* out_lp_dev,
                                        void* scratch_dev,
                                        void* stream,
                                        std::string& err);

// Fused 4-way Split-K Q6_32 down + 2-tile 64-block FP8 up Hyper-Connection Read (batch <= 8):
//   1. hc_down_splitk_q6_tc_kernel: 4-way Split-K Q6_32 down[256, 8192] + fused block_inject (64+4=68 blocks, 2.6 waves on 26 SMs!).
//   2. hc_up_silu_mix_4sk_fp8_tc_kernel: 64 blocks (2 tiles of 16 hidden dims/block) -> 4x less partial reduction + expf overhead!
bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16 = nullptr,
                                float* inject_out_dev = nullptr,
                                uint16_t* mixed_f16_dev = nullptr,
                                bool inject_std_order = false,
                                uint8_t* q8pkt16_dev = nullptr,
                                bool* q8pkt16_written = nullptr);
// q8pkt16_dev (sm_61, batch <= 8): the up/mix kernel also writes the interleaved Q8_16 packet of mixed
// (quantize_f32_to_q8_16_interleaved layout: even, odd, bias12, scales) there; *q8pkt16_written says if it did.

// Fused Split-K Hyper-Connection Read (2 kernels total instead of 5: eliminates gr_down_silu, gr_pre_gated_mix,
// and fixes hc.down's 16-block SM under-utilization -> 128 blocks!):
//   1. hc_down_splitk_fp8_batch: computes 8-way Split-K partial of down[256, 8192] @ xn[B, 8192] into `partial_dev` (size >= 8*B*256 floats).
//   2. hc_up_silu_mix_fp8_batch: reduces partial -> silu(x/4) -> up[8192, 256] -> mixed[B, 2048] = 0.25 * sum_c xn[B,c] * sigmoid(gate[B,c]).
// Requires 1 <= batch <= 8, down.rows == 256, down.cols == 8192, up.rows == 8192, up.cols == 256.
bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16 = nullptr,
                             float* inject_out_dev = nullptr);
// y[rows] = W_bf16[rows, cols] @ x[cols]
// Requires cols % 8 == 0.
bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err);

// Batched weight-reuse BF16 GEMV for 1 <= batch <= 8:
//   y[b, rows] = W_bf16[rows, cols] @ x[b, cols]
bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err);

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs):
//   y_a[b, rows] = w_a[rows, cols] @ x[b, cols]
//   y_b[b, rows] = w_b[rows, cols] @ x[b, cols]
// Eliminates cudaMemsetAsync + split-K atomics and halves launch overhead.
bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err);

// Fused top-K NVFP4 routed experts (ModelOpt raw safetensors packed slot layout):
//   inter_dev[k, r] = silu(gate_k[r] @ x) * (up_k[r] @ x)    for k=0..topk-1, r=0..inter_dim-1
//   out_dev[r]      = sum_{k=0..topk-1} weights_dev[k] * (down_k[r] @ inter_dev[k])
// slot_ptrs_dev points to an array of `topk` device pointers, each pointing to a packed
// Qwen4A3BShape::kExpertSlotBytes slot in VRAM (either cache hit or staging slab).
bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap = 0.0f,
                        float up_softcap = 0.0f);

// Fused Shared Expert for 1 <= batch <= 8: replaces 5 separate kernels (shared_gate, shared_up, swiglu,
// shared_down, shared_expert_gate) with 1 x->FP16 pre-convert (reusable by MoE!) + 2 zero-barrier TC kernels!
// Writes x_f16_dev [batch, hidden_size] (FP16), out_dev [batch, hidden_size], gate_scalar_dev [batch].
bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err);

// Fused Block-32 MXFP8 Shared Expert for 1 <= batch <= 16:
//   W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling
//   (zero activation quantization error, zero FP16 scale underflow, full sm_120a/121a/89/86 parity).
//   Supports dense_bf16 fallback when bf16_ref != nullptr.
// Writes x_f16_dev [batch, hidden_size] (FP16, reusable by MoE!), out_dev [batch, hidden_size], gate_scalar_dev [batch].
// inter_f16_dev needs >= batch * gate_w.rows * sizeof(uint16_t) bytes.
bool shared_expert_fused_mxfp8_batch(const MxFp8Matrix& gate_w,
                                     const MxFp8Matrix& up_w,
                                     const MxFp8Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool x_f16_ready = false);

// Phase 14A: Fused Blackwell NVFP4 Shared Expert (Gate+Up+SwiGLU + shared_expert_gate + x->FP16 + Down,
// optionally fusing `* sigmoid(gate_scalar[b])` into the Down store epilogue when apply_sigmoid_gate == true).
// Handles 1 <= batch <= 16 in 2 kernel launches total (eliminates standalone f32->f16 conversion launch!).
// Requires gate_w.cols % 64 == 0, gate_w.rows % 64 == 0, down_w.rows == gate_w.cols, down_w.cols == gate_w.rows.
bool shared_expert_fused_nvfp4_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const Nvfp4Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool apply_sigmoid_gate = false,
                                     bool x_f16_ready = false);

// Phase 14A: Fused Blackwell NVFP4 Hyper-Connection Read (4-way Split-K NVFP4 hc.down + block_inject,
// 2-tile 64-block NVFP4 hc.up + silu(x/4) + pre_gated_mix). Supports 1 <= batch <= 8, [256, 8192] & [8192, 256].
bool hc_read_fused_nvfp4_batch(const Nvfp4Matrix& down,
                               const Nvfp4Matrix& up,
                               const float* xn_dev,
                               float* partial_dev,
                               float* mixed_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err,
                               const uint16_t* block_inject_bf16 = nullptr,
                               float* inject_out_dev = nullptr);

// Returns true when Blackwell sm_100+/sm_120a native W4A4 FP4 Tensor Core prefill MoE is available & enabled
// (default enabled on sm_100+, toggleable via EXTENSA_PREFILL_FP4_TC=1/0).
bool prefill_fp4_tc_enabled();

// Toggle legacy N=32 FP4 TC path (for A/B micro-benchmarks and diagnostics; default false = wide-tile fused N=64/N=128).
void set_prefill_fp4_tc_legacy_mode(bool legacy);

// Minimum token multiplicity per expert routed to native W4A4 FP4 TC (8 for wide-tile kernels, 32 for legacy N=32).
uint32_t prefill_fp4_tc_min_cnt();

// Scratch bytes required for quantized NVFP4 activations of shape [n_rows, cols] (data + UE4M3 scales + FP32 row scales).
inline uint64_t nvfp4_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t data_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t sc_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t rsc_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return data_b + sc_b + rsc_b;
}

// Grouped batched NVFP4 routed experts for B <= 32 tokens (prefill & DFlash2 verification):
// Reads each unique hit expert's weights ONCE across up to 8 routed tokens!
// When x_f16_dev != nullptr, uses zero-barrier direct-FP16 TC kernels (~275+ GB/s, 87% GDDR7 roof!).
// If x_f16_ready is true, skips converting x_dev -> x_f16_dev (reusing shared_expert_fused's x_f16!).
// When x_fp4_scratch_dev & inter_fp4_scratch_dev are supplied on Blackwell sm_120a with batch >= 1024
// (or force_fp4_tc = true), high-multiplicity experts (cnt >= 32) run on native mma.m16n8k64 NVFP4 Tensor Cores!
bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out = true,
                                 uint16_t* x_f16_dev = nullptr,
                                 bool x_f16_ready = false,
                                 const uint32_t* num_unique_dev = nullptr,
                                 float gate_softcap = 0.0f,
                                 float up_softcap = 0.0f,
                                 uint8_t* x_fp4_scratch_dev = nullptr,
                                 bool x_fp4_ready = false,
                                 uint8_t* inter_fp4_scratch_dev = nullptr,
                                 uint32_t wave_total_pairs = 0u,
                                 bool wave_has_small_cnt = true,
                                 bool force_fp4_tc = false);

// sm_61 Pascal dp4a grouped NVFP4 routed experts: same contract as nvfp4_experts_batch_grouped
// using int8-unpacked E2M1 __dp4a kernels (separate entry so the FP16/FP4 TC path stays untouched).
// x_q8_scratch: batch*hidden q8 bytes; x_sc_scratch: batch*(hidden/32) scale floats;
// inter_q8: pairs*inter q8 bytes; inter_sc: pairs*(inter/16) scale floats.
bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
                                    float* out_dev,
                                    uint32_t batch,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    void* stream,
                                    std::string& err,
                                    bool zero_out = true,
                                    bool x_q8_ready = false,
                                    const uint32_t* num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f,
                                    unsigned long long* det_acc = nullptr);

// EXTENSA_MOE_DET: out[i] += det_acc[i] * 2^-36 and det_acc[i] = 0 for i < n (after grouped launches given det_acc).
bool moe_det_flush(unsigned long long* acc, float* out, uint32_t n, void* stream, std::string& err);

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: writes 32 int32 (16 codes x 2 words,
// each word = 4 bytes of the repeated code) so unit tests can assert every code maps to 2x magnitude.
bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err);

// sm_61 INT8 scratch slab lifecycle: ensure_sm61_q8_scratch pre-allocates outside CUDA stream
// capture (call once at startup); reset_sm61_q8_scratch_state must be called before cudaDeviceReset
// (--idle-sleep wake-up) so the slab pointer is not left dangling in the destroyed context.
bool ensure_sm61_q8_scratch(std::string& err);

// sm_61 pre-quantized activations (fused x quantize): sm61_q8_prequant_target returns the scratch q8 bytes / per-32
// scales a producer kernel may fill for rows x cols (false: not available, quantize as usual). After enqueuing that
// producer, sm61_q8_prequant_mark(x, rows, cols) lets the next sm_61 NVFP4 GEMV of the same x skip its quantize.
bool sm61_q8_prequant_target(uint32_t rows, uint32_t cols, uint8_t*& x_q8, float*& x_sc, std::string& err);
void sm61_q8_prequant_mark(const float* x, uint32_t rows, uint32_t cols, uint32_t fmt = 0u);
// Q6 form (quantize_x_q8_sm61: permuted bytes, per-16 sums x 32, per-32 scales; cols % 1024 == 0) for the sm_61 HC
// down read; mark with fmt = 1.
bool sm61_q8q6_prequant_target(uint32_t rows, uint32_t cols, uint8_t*& x_q8, int32_t*& x_sum16, float*& x_sc,
                               std::string& err);

// EXTENSA_EXACT_CHECK=1 (diagnostic): device pool (allocated with the sm_61 scratch, outside capture), word compare
// of two device buffers accumulated on the GPU, and a synchronous read of the totals.
bool debug_exact_check_enabled();
void* debug_pool_alloc(size_t bytes);
void debug_cmp_words(const void* a, const void* b, uint32_t n_words, void* stream);
bool debug_cmp_report(unsigned long long& words, unsigned long long& diffs);

// sm_61 MoE router (Q6, 256 rows) + top-8 + device route plan in one launch: same outputs as gemv_q6_batch followed
// by dflash2_kernels::moe_router_top8_and_plan_batch (EXTENSA_ROUTER_FUSE=0 disables). handled = false: not
// applicable (nothing enqueued), use the two calls.
bool router_q6_top8_plan_sm61(const Q6Matrix& w, const float* x_dev, float* logits_dev, uint32_t batch, int32_t* ids_dev,
                              float* weights_dev, const int32_t* layer_expert_to_slot_dev, const uint8_t* cache_base,
                              uint64_t slot_bytes, const uint8_t** out_unique_slots_dev, uint32_t* out_unique_off_dev,
                              uint32_t* out_unique_cnt_dev, uint32_t* out_pair_tok_dev, float* out_pair_w_dev,
                              uint32_t* out_num_unique_hits_dev, bool pack_weights_after_ids, void* packed_mirror_dev,
                              void* stream, std::string& err, bool& handled);
void reset_sm61_q8_scratch_state(bool free_device_mem = false);

}  // namespace extensa::ops
