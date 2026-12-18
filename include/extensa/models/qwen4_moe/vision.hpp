#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/ops/gemm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::models::qwen4_moe {

class Qwen4NpuVisionBackend;
struct NpuVisionStats;

struct VisionConfig {
    bool has_vision{false};
    uint32_t depth{27};
    uint32_t hidden_size{1152};
    uint32_t intermediate_size{4304};
    uint32_t num_heads{16};
    uint32_t head_dim{72};
    uint32_t in_channels{3};
    uint32_t patch_size{16};
    uint32_t temporal_patch_size{2};
    uint32_t spatial_merge_size{2};
    uint32_t out_hidden_size{2048};
    uint32_t num_position_embeddings{2304};  // 48 x 48
    double rope_theta{10000.0};

    // Preprocessor defaults from preprocessor_config.json
    uint64_t min_pixels{65536};
    uint64_t max_pixels{16777216};
    float image_mean[3]{0.5f, 0.5f, 0.5f};
    float image_std[3]{0.5f, 0.5f, 0.5f};

    // Special token IDs from config.json
    int32_t vision_start_token_id{248053};
    int32_t vision_end_token_id{248054};
    int32_t image_token_id{248056};
    int32_t video_token_id{248057};

    uint32_t pos_grid_side() const {
        uint32_t s = 1;
        while ((s + 1u) * (s + 1u) <= num_position_embeddings) ++s;
        return s;
    }
    uint32_t patch_input_dim() const {
        return in_channels * temporal_patch_size * patch_size * patch_size;
    }
    uint32_t merge_hidden_size() const {
        return hidden_size * spatial_merge_size * spatial_merge_size;
    }
};

struct RgbImage {
    uint32_t width{0};
    uint32_t height{0};
    std::vector<uint8_t> pixels;  // [height, width, 3] RGB row-major
};

struct ImageGridTHW {
    uint32_t t{1};
    uint32_t h{0};
    uint32_t w{0};

    uint32_t num_patches() const { return t * h * w; }
    uint32_t merged_tokens(uint32_t merge_size = 2) const {
        return t * (h / merge_size) * (w / merge_size);
    }
};

struct PreprocessedImage {
    ImageGridTHW grid;
    // [num_patches, in_channels * temporal_patch_size * patch_size * patch_size] in 2x2 merge-block order
    std::vector<float> patches;
};

struct RopePos3D {
    int32_t t{0};
    int32_t h{0};
    int32_t w{0};
};

struct VisionEmbeddingBatch {
    std::vector<uint16_t> embeddings_bf16;  // [total_tokens, out_hidden_size]
    std::vector<ImageGridTHW> grids;
    uint32_t total_tokens{0};
};

// Load vision_config + preprocessor_config.json from model_dir.
// Sets out.has_vision = false (still returns true) if checkpoint has no vision_config.
bool load_vision_config(const std::string& model_dir, VisionConfig& out, std::string& err);

// Base64 & data URI helpers (zero external deps).
bool decode_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err);
bool parse_data_uri_base64(std::string_view uri,
                           std::string& out_mime,
                           std::vector<uint8_t>& out_bytes,
                           std::string& err);

// Self-contained image decoders (PNG, JPEG baseline/progressive, PPM/PGM, BMP -> RGB8).
bool decode_image_bytes(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_image_file(const std::string& path, RgbImage& out, std::string& err);

// Qwen2VL/Qwen4 smart_resize + bicubic resize + normalization + 2x2 merge-block patchification.
bool smart_resize(uint32_t height,
                  uint32_t width,
                  uint32_t factor,
                  uint64_t min_pixels,
                  uint64_t max_pixels,
                  uint32_t& out_h,
                  uint32_t& out_w,
                  std::string& err);

RgbImage resize_rgb_bicubic(const RgbImage& src, uint32_t dst_w, uint32_t dst_h);

bool preprocess_image(const RgbImage& img,
                      const VisionConfig& cfg,
                      PreprocessedImage& out,
                      std::string& err,
                      uint64_t max_pixels_override = 0);

// Deterministic, conversation-length-invariant per-image max_pixels cap.
// Independent of total image count and runtime elastic KV shrink so earlier images in multi-turn
// sessions keep identical grids, 128-bit ImageSpanKeys, KV prefix hits, and vision embedding hits.
inline uint64_t compute_stable_image_max_pixels(const VisionConfig& cfg,
                                                uint32_t max_ctx,
                                                uint64_t initial_vram_budget_bytes) {
    const uint64_t patch_px = static_cast<uint64_t>(cfg.patch_size) * cfg.patch_size;
    const uint64_t ms = cfg.spatial_merge_size;
    const uint64_t px_per_tok = patch_px * ms * ms;
    const uint64_t single_img_ctx_tok = std::max<uint64_t>(64ull, static_cast<uint64_t>(max_ctx) / 4ull);
    uint64_t cap = std::min<uint64_t>(cfg.max_pixels, single_img_ctx_tok * px_per_tok);
    const uint64_t usable_act = (initial_vram_budget_bytes > (180ull << 20))
                                    ? (initial_vram_budget_bytes - (180ull << 20))
                                    : (64ull << 20);
    const uint64_t max_single_img_patches = std::clamp<uint64_t>(usable_act / 43008ull, 256ull, 16384ull);
    cap = std::min<uint64_t>(cap, max_single_img_patches * patch_px);
    return std::max<uint64_t>(cfg.min_pixels, cap);
}

struct VisionGpuChunk {
    size_t start{0};
    size_t count{0};
    uint32_t total_patches{0};
};

// Partition per-image patch counts into contiguous GPU ViT batches bounded by `max_batch_patches`.
// Always places at least one image per chunk so oversized single images still make progress.
inline std::vector<VisionGpuChunk> plan_vision_gpu_chunks(const std::vector<uint32_t>& image_patches,
                                                          uint32_t max_batch_patches) {
    std::vector<VisionGpuChunk> chunks;
    const uint32_t limit = std::max<uint32_t>(1u, max_batch_patches);
    size_t i = 0u;
    while (i < image_patches.size()) {
        VisionGpuChunk c;
        c.start = i;
        c.count = 1u;
        c.total_patches = image_patches[i];
        ++i;
        while (i < image_patches.size() &&
               static_cast<uint64_t>(c.total_patches) + image_patches[i] <= limit) {
            c.total_patches += image_patches[i];
            ++c.count;
            ++i;
        }
        chunks.push_back(c);
    }
    return chunks;
}

// Expand each single <|image_pad|> placeholder in `token_ids` to grid.merged_tokens() copies.
bool expand_image_pads(std::vector<int32_t>& token_ids,
                       const std::vector<ImageGridTHW>& grids,
                       const VisionConfig& cfg,
                       std::string& err);

// Compute exact Qwen4 3D mRoPE positions [T, H, W] for every token in `token_ids` and the post-prefill rope_delta.
bool compute_mrope_positions(const std::vector<int32_t>& token_ids,
                             const std::vector<ImageGridTHW>& grids,
                             const VisionConfig& cfg,
                             std::vector<RopePos3D>& out_pos3d,
                             int32_t& out_rope_delta,
                             std::string& err);

// On-demand host-RAM Qwen4 Vision Encoder (0 VRAM at rest; streams blocks into borrowed or transient VRAM,
// or executes asynchronously on Intel NPU with 0 MiB VRAM borrowed when EXTENSA_NPU_VISION=1).
class Qwen4VisionEncoder {
public:
    Qwen4VisionEncoder();
    ~Qwen4VisionEncoder();

    Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
    Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

    // Reads config metadata only (0 weight bytes loaded until first image is encoded).
    bool init(const std::string& model_dir, std::string& err);
    bool is_available() const { return cfg_.has_vision; }
    bool weights_loaded() const { return loaded_; }
    const VisionConfig& config() const { return cfg_; }

    // Loads only patch_embed + pos_embed (~8.8 MB) for warm NPU .blob runs (skips 893 MB disk read!).
    bool ensure_pos_weights_loaded(std::string& err);

    // Loads all 333 BF16 vision tensors from raw safetensors into host RAM on first call.
    bool ensure_weights_loaded(std::string& err);
    void release();

    // Opt-in Intel NPU Vision backend (EXTENSA_NPU_VISION=1, 0 MiB VRAM borrowed).
    bool npu_available() const;
    bool can_encode_on_npu(const std::vector<PreprocessedImage>& images) const;
    bool encode_images_npu(const std::vector<PreprocessedImage>& images,
                           VisionEmbeddingBatch& out,
                           NpuVisionStats* stats,
                           std::string& err);

    // Estimate temporary VRAM needed to encode `total_patches` patches (weights + activations + cuBLAS ws).
    uint64_t estimate_workspace_bytes(uint32_t total_patches) const;

    // Encode one or more preprocessed images on GPU into BF16 [total_merged_tokens, out_hidden_size].
    // If `borrowed_vram` is non-null, executes strictly inside that borrowed buffer (zero extra cudaMalloc!).
    // If `borrowed_vram` is null, allocates a transient VramArena and releases it before returning.
    bool encode_images(const std::vector<PreprocessedImage>& images,
                       VisionEmbeddingBatch& out,
                       ops::BlasContext* blas,
                       void* stream,
                       void* copy_stream,
                       uint8_t* borrowed_vram,
                       uint64_t borrowed_vram_bytes,
                       std::string& err);

private:
    struct BlockLayout {
        uint64_t norm1_w_off{0}, norm1_b_off{0};
        uint64_t qkv_w_off{0}, qkv_b_off{0};
        uint64_t proj_w_off{0}, proj_b_off{0};
        uint64_t norm2_w_off{0}, norm2_b_off{0};
        uint64_t fc1_w_off{0}, fc1_b_off{0};
        uint64_t fc2_w_off{0}, fc2_b_off{0};
        uint64_t total_bytes{0};
    };
    struct MergerLayout {
        uint64_t norm_w_off{0}, norm_b_off{0};
        uint64_t fc1_w_off{0}, fc1_b_off{0};
        uint64_t fc2_w_off{0}, fc2_b_off{0};
        uint64_t total_bytes{0};
    };
    struct PatchPosLayout {
        uint64_t patch_w_off{0}, patch_b_off{0};
        uint64_t pos_w_off{0};
        uint64_t total_bytes{0};
    };

    void compute_layouts();

    std::string model_dir_;
    VisionConfig cfg_{};
    bool pos_loaded_{false};
    bool loaded_{false};

    PatchPosLayout patch_pos_layout_{};
    BlockLayout block_layout_{};
    MergerLayout merger_layout_{};

    std::vector<uint8_t> host_patch_pos_;
    std::vector<std::vector<uint8_t>> host_blocks_;
    std::vector<uint8_t> host_merger_;
    std::unique_ptr<Qwen4NpuVisionBackend> npu_;
};

namespace vision_kernels {

// Standard LayerNorm: out[r, d] = ((in[r, d] - mean) / sqrt(var + eps)) * w[d] + b[d].
bool layernorm_f32(const float* in_dev,
                   const float* w_dev,
                   const float* b_dev,
                   float* out_dev,
                   uint32_t rows,
                   uint32_t dim,
                   float eps,
                   void* stream,
                   std::string& err);

// In-place bias addition: y[r, d] += bias[d].
bool add_bias_f32(float* y_dev,
                  const float* bias_dev,
                  uint32_t rows,
                  uint32_t dim,
                  void* stream,
                  std::string& err);

// Fused residual + bias add: residual[r, d] += y[r, d] + bias[d].
bool residual_add_bias_f32(float* residual_dev,
                           const float* y_dev,
                           const float* bias_dev,
                           uint32_t rows,
                           uint32_t dim,
                           void* stream,
                           std::string& err);

// Bilinear (align_corners=True) 2D learned pos_embed interpolation added into hidden[0..t*h*w-1, dim].
bool add_pos_embed_bilinear(float* hidden_dev,
                            const uint16_t* pos_embed_bf16_dev,
                            uint32_t pos_side,
                            uint32_t grid_t,
                            uint32_t grid_h,
                            uint32_t grid_w,
                            uint32_t merge_size,
                            uint32_t hidden_size,
                            void* stream,
                            std::string& err);

// Add QKV bias + apply exact 2D axial RoPE (rotate_half over full head_dim) in-place to Q and K in qkv[N, 3, H, D].
bool apply_rope_2d_qkv(float* qkv_dev,
                       const float* bias_qkv_dev,
                       uint32_t grid_t,
                       uint32_t grid_h,
                       uint32_t grid_w,
                       uint32_t merge_size,
                       uint32_t num_heads,
                       uint32_t head_dim,
                       float rope_theta,
                       void* stream,
                       std::string& err);

// O(N)-memory tiled bidirectional Flash-style self-attention over qkv[N, 3, H, D] -> attn_out[N, H * D].
bool flash_attn_bidir_f32(const float* qkv_dev,
                          float* attn_out_dev,
                          uint32_t seq_len,
                          uint32_t num_heads,
                          uint32_t head_dim,
                          void* stream,
                          std::string& err);

// Pack qkv[N, 3, H, D] FP32 -> Q_h[H, N, D] BF16 (pre-scaled by 1/sqrt(D)), K_h[H, N, D] BF16, V_h_T[H, D, N] BF16.
bool pack_qkv_heads_bf16(const float* qkv_dev,
                         uint16_t* q_h_bf16_dev,
                         uint16_t* k_h_bf16_dev,
                         uint16_t* v_ht_bf16_dev,
                         uint32_t seq_len,
                         uint32_t num_heads,
                         uint32_t head_dim,
                         void* stream,
                         std::string& err);

// Row-wise FP32 softmax -> BF16 probabilities: out_bf16[r, c] = bf16(softmax(scores_f32[r, :])[c]).
bool softmax_rows_f32_to_bf16(const float* scores_f32_dev,
                              uint16_t* probs_bf16_dev,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream,
                              std::string& err);

// Scatter single-head tile output [bq, D] into attn_out[q0..q0+bq-1, h, D].
bool scatter_head_out_f32(const float* head_tile_dev,
                          float* attn_out_dev,
                          uint32_t q0,
                          uint32_t bq,
                          uint32_t head_idx,
                          uint32_t num_heads,
                          uint32_t head_dim,
                          void* stream,
                          std::string& err);

// Fused bias + gelu_pytorch_tanh (used in ViT block MLP).
bool bias_gelu_tanh_f32(float* x_dev,
                        const float* bias_dev,
                        uint32_t rows,
                        uint32_t dim,
                        void* stream,
                        std::string& err);

// Fused bias + exact erf GELU (used in Qwen4 Vision PatchMerger).
bool bias_gelu_exact_f32(float* x_dev,
                         const float* bias_dev,
                         uint32_t rows,
                         uint32_t dim,
                         void* stream,
                         std::string& err);

// Fused bias + FP32 -> BF16 conversion (final merger output).
bool add_bias_f32_to_bf16(const float* in_dev,
                          const float* bias_dev,
                          uint16_t* out_bf16_dev,
                          uint32_t rows,
                          uint32_t dim,
                          void* stream,
                          std::string& err);

}  // namespace vision_kernels

}  // namespace extensa::models::qwen4_moe
