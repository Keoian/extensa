#pragma once

#include <cstdint>

namespace extensa::models::qwen4_moe {

// Compile-time geometry for Qwen4-35B-A3B (`qwen4_moe`).
// Shared by host C++20, CUDA sm_120a kernels, and AVX-VNNI CPU workers.
struct Qwen4A3BShape {
    static constexpr uint32_t kHiddenSize = 2048;
    static constexpr uint32_t kNumLayers = 40;
    static constexpr uint32_t kFullAttnInterval = 4;  // layers 3, 7, 11, ..., 39
    static constexpr uint32_t kNumGdnLayers = 30;
    static constexpr uint32_t kNumQsaLayers = 10;

    // 4-stream gated residual hyper-connections
    static constexpr uint32_t kHcCount = 4;
    static constexpr uint32_t kHcLowRank = 256;
    static constexpr uint32_t kHcStreamDim = kHcCount * kHiddenSize;  // 8192

    // Gated DeltaNet (linear attention)
    static constexpr uint32_t kGdnKeyHeads = 16;
    static constexpr uint32_t kGdnValHeads = 32;
    static constexpr uint32_t kGdnHeadDim = 128;
    static constexpr uint32_t kGdnConvKernel = 4;
    static constexpr uint32_t kGdnKeyDim = kGdnKeyHeads * kGdnHeadDim;  // 2048
    static constexpr uint32_t kGdnValDim = kGdnValHeads * kGdnHeadDim;  // 4096
    static constexpr uint32_t kGdnQkvDim = 2 * kGdnKeyDim + kGdnValDim; // 8192

    // Qwen Sparse Attention (QSA)
    static constexpr uint32_t kQsaQHeads = 16;
    static constexpr uint32_t kQsaKvHeads = 2;
    static constexpr uint32_t kQsaHeadDim = 256;
    static constexpr uint32_t kQsaQDim = kQsaQHeads * kQsaHeadDim;      // 4096
    static constexpr uint32_t kQsaQProjOut = 2 * kQsaQDim;              // 8192 (Q + sigmoid output gate)
    static constexpr uint32_t kQsaKvDim = kQsaKvHeads * kQsaHeadDim;    // 512
    static constexpr uint32_t kQsaRopeDim = kQsaHeadDim / 4;            // 64 (partial_rotary_factor=0.25)

    // QSA MQA Indexer
    static constexpr uint32_t kIdxQHeads = 4;
    static constexpr uint32_t kIdxKvHeads = 1;
    static constexpr uint32_t kIdxHeadDim = 128;
    static constexpr uint32_t kIdxCompressRatio = 4;
    static constexpr uint32_t kIdxBudget = 2048;
    static constexpr uint32_t kIdxProjOut = (kIdxQHeads + kIdxKvHeads) * kIdxHeadDim;  // 640

    // Mixture of Experts (NVFP4 W4A4, group_size=16)
    static constexpr uint32_t kNumExperts = 256;
    static constexpr uint32_t kTopK = 8;
    static constexpr uint32_t kTotalExperts = kNumLayers * kNumExperts;  // 10,240
    static constexpr uint32_t kMoeInter = 512;
    static constexpr uint32_t kSharedInter = 512;
    static constexpr uint32_t kNvfp4GroupSize = 16;

    // PLE N-gram table (at 0-indexed layer 1)
    static constexpr uint32_t kPleLayerIndex = 1;
    static constexpr uint32_t kPleNumShards = 128;
    static constexpr uint32_t kPleRowDim = 128;       // FP8 E4M3 bytes per row per head
    static constexpr uint32_t kPleNumHeads = 16;      // 2 n-gram orders (2,3) x 8 heads_per_ngram
    static constexpr uint32_t kPleEmbedDim = 2048;    // 16 * 128

    // Vocabulary
    static constexpr uint32_t kVocabSize = 248320;
    static constexpr int32_t kEosTokenId = 248046;          // <|im_end|>
    static constexpr int32_t kEotTokenId = 248044;          // <|endoftext|>
    static constexpr int32_t kVisionStartTokenId = 248053;  // <|vision_start|>
    static constexpr int32_t kVisionEndTokenId = 248054;    // <|vision_end|>
    static constexpr int32_t kImagePadTokenId = 248056;     // <|image_pad|>
    static constexpr int32_t kVideoPadTokenId = 248057;     // <|video_pad|>

    // Uniform packed NVFP4 expert slot layout (256-byte aligned!)
    // Matches RadixArk ModelOpt: gate_proj [512, 2048], up_proj [512, 2048], down_proj [2048, 512]
    static constexpr uint64_t kGateDataBytes = static_cast<uint64_t>(kMoeInter) * (kHiddenSize / 2);       // 524,288
    static constexpr uint64_t kGateScaleBytes = static_cast<uint64_t>(kMoeInter) * (kHiddenSize / 16);     // 65,536
    static constexpr uint64_t kUpDataBytes = kGateDataBytes;                                               // 524,288
    static constexpr uint64_t kUpScaleBytes = kGateScaleBytes;                                             // 65,536
    static constexpr uint64_t kDownDataBytes = static_cast<uint64_t>(kHiddenSize) * (kMoeInter / 2);       // 524,288
    static constexpr uint64_t kDownScaleBytes = static_cast<uint64_t>(kHiddenSize) * (kMoeInter / 16);     // 65,536
    static constexpr uint64_t kScalesMetaBytes = 256;  // 6x F32 global scales (input_scale + weight_scale_2) padded to 256B

    static constexpr uint64_t kGateDataOff = 0;
    static constexpr uint64_t kGateScaleOff = kGateDataOff + kGateDataBytes;
    static constexpr uint64_t kUpDataOff = kGateScaleOff + kGateScaleBytes;
    static constexpr uint64_t kUpScaleOff = kUpDataOff + kUpDataBytes;
    static constexpr uint64_t kDownDataOff = kUpScaleOff + kUpScaleBytes;
    static constexpr uint64_t kDownScaleOff = kDownDataOff + kDownDataBytes;
    static constexpr uint64_t kMetaOff = kDownScaleOff + kDownScaleBytes;
    static constexpr uint64_t kExpertSlotBytes = kMetaOff + kScalesMetaBytes;  // 1,769,728 B (~1.688 MiB)

    // SC6 lossless 6-bit offset-packed UE4M3 scales (4 scales -> 3 bytes, -49,152 B = -48 KiB/expert -> +92..95 VRAM slots!)
    static constexpr uint64_t kGateScaleSc6Bytes = (kGateScaleBytes * 3ull) / 4ull;  // 49,152 (256B aligned)
    static constexpr uint64_t kUpScaleSc6Bytes = (kUpScaleBytes * 3ull) / 4ull;      // 49,152 (256B aligned)
    static constexpr uint64_t kDownScaleSc6Bytes = (kDownScaleBytes * 3ull) / 4ull;  // 49,152 (256B aligned)

    static constexpr uint64_t kSc6GateDataOff = 0;
    static constexpr uint64_t kSc6GateScaleOff = kSc6GateDataOff + kGateDataBytes;        //   524,288
    static constexpr uint64_t kSc6UpDataOff = kSc6GateScaleOff + kGateScaleSc6Bytes;      //   573,440
    static constexpr uint64_t kSc6UpScaleOff = kSc6UpDataOff + kUpDataBytes;              // 1,097,728
    static constexpr uint64_t kSc6DownDataOff = kSc6UpScaleOff + kUpScaleSc6Bytes;        // 1,146,880
    static constexpr uint64_t kSc6DownScaleOff = kSc6DownDataOff + kDownDataBytes;        // 1,671,168
    static constexpr uint64_t kSc6MetaOff = kSc6DownScaleOff + kDownScaleSc6Bytes;        // 1,720,320
    static constexpr uint64_t kSc6ExpertSlotBytes = kSc6MetaOff + kScalesMetaBytes;       // 1,720,576 B (~1.641 MiB)

    static constexpr bool is_qsa_layer(uint32_t layer) {
        return ((layer + 1) % kFullAttnInterval) == 0;
    }

    static_assert(kNumGdnLayers + kNumQsaLayers == kNumLayers);
    static_assert(kExpertSlotBytes % 256 == 0, "Expert slot must be 256-byte aligned");
    static_assert(kSc6GateScaleOff % 256 == 0 && kSc6UpDataOff % 256 == 0 && kSc6UpScaleOff % 256 == 0);
    static_assert(kSc6DownDataOff % 256 == 0 && kSc6DownScaleOff % 256 == 0 && kSc6MetaOff % 256 == 0);
    static_assert(kSc6ExpertSlotBytes % 256 == 0, "SC6 expert slot must be 256-byte aligned");
    static_assert(kExpertSlotBytes - kSc6ExpertSlotBytes == 49152ull, "SC6 must save exact 48 KiB/expert");
    static_assert(kGdnKeyDim * 2 + kGdnValDim == kGdnQkvDim);
    static_assert(kPleNumHeads * kPleRowDim == kPleEmbedDim);
};

}  // namespace extensa::models::qwen4_moe
