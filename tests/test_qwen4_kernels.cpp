#include "test_common.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_prefill_moe.hpp"
#endif

namespace extensa::ops {
void set_moe_stream8_override(int mode);
bool moe_stream8_enabled();
void set_router_top8_first_override(int mode);
bool router_top8_first_enabled();
bool moe_router_top8_fast(const float* logits_dev,
                          int32_t* ids_dev,
                          float* weights_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);
}  // namespace extensa::ops

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_expert_store_parity() {
#ifdef _WIN32
    std::printf("[SKIP] real expert store parity (--expert-store mmap is Linux-only)\n");
#else
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    const char* store = std::getenv("EXTENSA_TEST_EXPERT_STORE");
    const char* model_dir = std::getenv("EXTENSA_TEST_MODEL_DIR");
    if (store == nullptr || model_dir == nullptr || store[0] == '\0' || model_dir[0] == '\0') {
        std::printf("[SKIP] real expert store parity (set EXTENSA_TEST_MODEL_DIR and EXTENSA_TEST_EXPERT_STORE)\n");
        return;
    }
    std::string err;
    SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    ExpertStoreSpec spec;
    EXTENSA_ASSERT_MSG(build_expert_store_spec(ar, spec, err), err.c_str());
    EXTENSA_ASSERT(spec.ops.size() == static_cast<size_t>(S::kTotalExperts) * 12u);
    uint64_t fp = 0;
    EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp, err), err.c_str());
    std::string why;
    EXTENSA_ASSERT_MSG(expert_store_is_valid(store, spec, fp, why), why.c_str());
    PinnedArena pa;
    EXTENSA_ASSERT_MSG(pa.init_file_backed(store, kExpertStoreHeaderBytes, spec.payload_bytes(), MapAdvice::Sequential, err),
                       err.c_str());
    std::sort(spec.ops.begin(), spec.ops.end(), [](const ExpertStoreCopyOp& a, const ExpertStoreCopyOp& b) {
        return a.dst_off < b.dst_off;
    });
    std::vector<uint8_t> src(S::kGateDataBytes);
    uint64_t compared = 0;
    for (const auto& op : spec.ops) {
        TensorInfo t;
        t.name = "expert op";
        t.shard_index = op.shard;
        t.file_offset = op.src_off;
        t.nbytes = op.nbytes;
        EXTENSA_ASSERT(op.nbytes <= src.size());
        EXTENSA_ASSERT_MSG(ar.read_tensor(t, src.data(), err), err.c_str());
        EXTENSA_ASSERT_MSG(std::memcmp(pa.host_base() + op.dst_off, src.data(), op.nbytes) == 0, "expert store byte mismatch");
        compared += op.nbytes;
        if (op.nbytes >= (64u << 10)) {
            (void) ::madvise(pa.host_base() + (op.dst_off & ~4095ull), op.nbytes, MADV_DONTNEED);
        }
    }
    for (uint64_t slot = 0; slot < S::kTotalExperts; ++slot) {
        const uint8_t* pad = pa.host_base() + slot * S::kExpertSlotBytes + S::kMetaOff + offsetof(ExpertMeta, pad);
        for (size_t i = 0; i < sizeof(ExpertMeta::pad); ++i) EXTENSA_ASSERT(pad[i] == 0);
    }
    std::printf("[PASS] real_expert_store_parity (%zu ops, %.2f GiB compared, pads zero)\n", spec.ops.size(),
                static_cast<double>(compared) / (1024.0 * 1024.0 * 1024.0));
#endif
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_metadata_and_tokenizer() {
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] real Qwen4 model tests (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }

    std::string err;
    extensa::models::qwen4_moe::Qwen4Config cfg;
    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::load_config(model_dir, cfg, err), err.c_str());
    std::string mismatch;
    EXTENSA_ASSERT_MSG(cfg.matches_a3b_shape(mismatch), mismatch.c_str());

    // Exact 36-token golden parity check against README-tokenizer.md (lines 50-86)!
    extensa::tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    EXTENSA_ASSERT(tok.vocab_size() == 248320);

    const std::vector<extensa::tokenizer::ChatMessage> msgs = {
        {"user", "Write a Python function to merge two sorted linked lists. <think>", ""},
    };
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "high";
    opts.add_generation_prompt = true;
    const auto got = tok.encode_chat(msgs, opts);

    const std::vector<int32_t> expected = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
        13, 361, 26003, 29, 248046, 198,
        248045, 74455, 198, 248068,
    };

    if (got != expected) {
        std::fprintf(stderr, "Tokenizer golden mismatch! got %zu vs expected %zu\n", got.size(), expected.size());
        for (size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
            const int32_t g = i < got.size() ? got[i] : -1;
            const int32_t e = i < expected.size() ? expected[i] : -1;
            if (g != e) {
                std::fprintf(stderr, "  idx %zu: got %d ('%s') != expected %d ('%s')\n",
                             i, g, tok.decode_token(g).c_str(), e, tok.decode_token(e).c_str());
            }
        }
        EXTENSA_ASSERT_MSG(false, "tokenizer golden parity failed");
    }
    std::printf("[PASS] tokenizer_golden_qwen4 (36/36 exact IDs including <think> anti-injection)\n");

    // Verify SafeTensorsArchive reads all 11 shards & IoUringStore matches pread byte-for-byte
    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    EXTENSA_ASSERT(ar.shards().size() == 11);

    const auto* t0 = ar.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    EXTENSA_ASSERT(t0 != nullptr);
    uint8_t ref_row[128]{};
    uint8_t uring_row[128]{};
    extensa::TensorInfo sub = *t0;
    sub.file_offset += 12345ull * 128;
    sub.nbytes = 128;
    EXTENSA_ASSERT_MSG(ar.read_tensor(sub, ref_row, err), err.c_str());

    extensa::IoUringStore io;
    EXTENSA_ASSERT_MSG(io.init({ar.shards()[t0->shard_index].path}, 32, /*use_direct_io=*/true, err), err.c_str());
    extensa::IoReadReq req{0, sub.file_offset, 128, uring_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&req, 1, err), err.c_str());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, uring_row, 128) == 0, "io_uring O_DIRECT bytes != pread");
    // Also verify O_DIRECT pread() fallback parity on the real NVMe shard
    uint8_t fallback_row[128]{};
    io.set_timeout_ms(0);
    extensa::IoReadReq fb_req{0, sub.file_offset, 128, fallback_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&fb_req, 1, err), err.c_str());
    EXTENSA_ASSERT(io.used_pread_fallback());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, fallback_row, 128) == 0, "io_uring O_DIRECT pread fallback bytes != pread");
    std::printf("[PASS] safetensors_11_shards + io_uring_o_direct_parity (O_DIRECT=%s, fallback=OK)\n",
                io.direct_io() ? "ON" : "OFF");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase2_kernels_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t b = 0;
        std::memcpy(&b, &v, 4);
        return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t b = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &b, 4);
        return v;
    };

    // 1. BF16 GEMV & FP8 GEMV parity
    {
        constexpr uint32_t R = 32, C = 256;
        std::vector<uint16_t> h_w(R * C);
        std::vector<float> h_x(C), ref_y(R, 0.0f);
        for (uint32_t c = 0; c < C; ++c) h_x[c] = std::cos(static_cast<float>(c) * 0.13f);
        for (uint32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                const float wv = std::sin(static_cast<float>(r * 17 + c * 5) * 0.07f);
                h_w[r * C + c] = f32_to_bf16(wv);
                acc += static_cast<double>(bf16_to_f32(h_w[r * C + c])) * static_cast<double>(h_x[c]);
            }
            ref_y[r] = static_cast<float>(acc);
        }

        auto* d_w = static_cast<uint16_t*>(vram.alloc(R * C * 2, 256));
        auto* d_x = static_cast<float*>(vram.alloc(C * 4, 256));
        auto* d_y = static_cast<float*>(vram.alloc(R * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16(d_w, d_x, d_y, R, C, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_y(R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y.data(), d_y, R * 4, err), err.c_str());
        float max_bf16_err = 0.0f;
        for (uint32_t r = 0; r < R; ++r) max_bf16_err = std::max(max_bf16_err, std::fabs(got_y[r] - ref_y[r]));
        EXTENSA_ASSERT_MSG(max_bf16_err < 1e-4f, "gemv_bf16 parity failed");

        ops::Fp8Matrix mat;
        mat.rows = R;
        mat.cols = C;
        mat.data = static_cast<uint8_t*>(vram.alloc(mat.data_bytes(), 256));
        mat.row_scales = static_cast<float*>(vram.alloc(mat.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w, mat.data, mat.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8(mat, d_x, d_y, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y.data(), d_y, R * 4, err), err.c_str());
        float max_fp8_err = 0.0f;
        for (uint32_t r = 0; r < R; ++r) {
            const float diff = std::fabs(got_y[r] - ref_y[r]);
            max_fp8_err = std::max(max_fp8_err, diff);
        }
        std::printf("  [debug] gemv_fp8: ref[0]=%.4f got[0]=%.4f ref[1]=%.4f got[1]=%.4f max_abs_err=%.4f\n",
                    ref_y[0], got_y[0], ref_y[1], got_y[1], max_fp8_err);
        EXTENSA_ASSERT_MSG(max_fp8_err < 0.5f, "gemv_fp8 parity failed");
        std::printf("[PASS] gemv_bf16 (max_err=%.2e) + gemv_fp8 (max_abs=%.4f)\n", max_bf16_err, max_fp8_err);

        // Also verify cuBLAS Tensor Core batched FP8 GEMM (B=4) matches gemv_fp8!
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        constexpr uint32_t B = 4;
        std::vector<float> h_xb(B * C);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) h_xb[b * C + c] = h_x[c] * (1.0f + 0.25f * static_cast<float>(b));
        }
        auto* d_xb = static_cast<float*>(vram.alloc(B * C * 4, 256));
        auto* d_yb = static_cast<float*>(vram.alloc(B * R * 4, 256));
        auto* d_w16 = static_cast<uint16_t*>(vram.alloc(R * C * 2, 256));
        auto* d_x16 = static_cast<uint16_t*>(vram.alloc(B * C * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xb, h_xb.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_batch(mat, d_xb, d_yb, B, d_w16, d_x16, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_yb(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_yb.data(), d_yb, B * R * 4, err), err.c_str());
        float max_gemm_err = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            const float mult = 1.0f + 0.25f * static_cast<float>(b);
            for (uint32_t r = 0; r < R; ++r) {
                max_gemm_err = std::max(max_gemm_err, std::fabs(got_yb[b * R + r] - got_y[r] * mult));
            }
        }
        std::printf("  [debug] cublas_gemm_fp8_batch: b0(ref=%.4f got=%.4f) b3(ref=%.4f got=%.4f) max_diff=%.4f\n",
                    got_y[0], got_yb[0], got_y[0] * 1.75f, got_yb[3 * R], max_gemm_err);
        EXTENSA_ASSERT_MSG(max_gemm_err < 0.25f, "gemm_fp8_batch parity failed");
        std::printf("[PASS] cublas_gemm_fp8_batch (B=4, max_diff_vs_gemv=%.2e)\n", max_gemm_err);
    }

    // 2. MoE Router top-8 softmax + renormalization parity
    {
        std::vector<float> h_logits(256);
        for (uint32_t i = 0; i < 256; ++i) h_logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
        auto* d_l = static_cast<float*>(vram.alloc(256 * 4, 256));
        auto* d_ids = static_cast<int32_t*>(vram.alloc(8 * 4, 256));
        auto* d_w = static_cast<float*>(vram.alloc(8 * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_l, h_logits.data(), 256 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_l, d_ids, d_w, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        int32_t got_ids[8];
        float got_w[8];
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids, d_ids, 32, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_w, d_w, 32, err), err.c_str());

        // CPU reference
        double mx = *std::max_element(h_logits.begin(), h_logits.end());
        std::vector<std::pair<double, int32_t>> probs(256);
        double sum = 0.0;
        for (int32_t i = 0; i < 256; ++i) {
            probs[i] = {std::exp(static_cast<double>(h_logits[i]) - mx), i};
            sum += probs[i].first;
        }
        for (auto& p : probs) p.first /= sum;
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        double top_sum = 0.0;
        for (int k = 0; k < 8; ++k) top_sum += probs[k].first;
        for (int k = 0; k < 8; ++k) {
            EXTENSA_ASSERT(got_ids[k] == probs[k].second);
            const double ref_w = probs[k].first / top_sum;
            EXTENSA_ASSERT(std::fabs(got_w[k] - ref_w) < 1e-5);
        }
        std::printf("[PASS] moe_router_top8 (exact top-8 IDs & renormalized weights)\n");
    }

    // 3. NVFP4 top-K expert MLP parity against exact CPU E2M1 x FP8 x scale2 reference
    {
        constexpr uint32_t H = 64, I = 32;
        constexpr uint64_t g_data = I * (H / 2), g_sc = I * (H / 16);
        constexpr uint64_t d_data = H * (I / 2), d_sc = H * (I / 16);
        constexpr uint64_t g_data_off = 0;
        constexpr uint64_t g_sc_off = g_data_off + g_data;
        constexpr uint64_t u_data_off = g_sc_off + g_sc;
        constexpr uint64_t u_sc_off = u_data_off + g_data;
        constexpr uint64_t d_data_off = u_sc_off + g_sc;
        constexpr uint64_t d_sc_off = d_data_off + d_data;
        constexpr uint64_t meta_off = align_up(d_sc_off + d_sc, 16);
        constexpr uint64_t slot_bytes = align_up(meta_off + sizeof(ExpertMeta), 256);

        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        // Use exact FP8 E4M3 value 0x38 = 1.0f, 0x40 = 2.0f, 0x30 = 0.5f
        std::vector<uint8_t> h_slot(slot_bytes, 0);
        auto fill_mat = [&](uint64_t doff, uint64_t soff, uint32_t rows, uint32_t cols, uint32_t seed) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < cols / 2; ++c) {
                    uint8_t lo = static_cast<uint8_t>((r * 3 + c * 5 + seed) & 15u);
                    uint8_t hi = static_cast<uint8_t>((r * 7 + c * 11 + seed + 1) & 15u);
                    h_slot[doff + r * (cols / 2) + c] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (uint32_t g = 0; g < cols / 16; ++g) {
                    h_slot[soff + r * (cols / 16) + g] = ((r + g + seed) & 1u) ? 0x38u : 0x30u;  // 1.0 or 0.5
                }
            }
        };
        fill_mat(g_data_off, g_sc_off, I, H, 1);
        fill_mat(u_data_off, u_sc_off, I, H, 2);
        fill_mat(d_data_off, d_sc_off, H, I, 3);
        ExpertMeta meta{};
        meta.gate_weight_scale2 = 0.25f;
        meta.up_weight_scale2 = 0.5f;
        meta.down_weight_scale2 = 0.125f;
        std::memcpy(h_slot.data() + meta_off, &meta, sizeof(meta));

        std::vector<float> h_x(H);
        for (uint32_t i = 0; i < H; ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.2f);
        const float rw = 0.75f;

        // CPU reference
        auto matvec_nvfp4 = [&](uint64_t doff, uint64_t soff, float s2, uint32_t rows, uint32_t cols,
                                const std::vector<float>& x) {
            std::vector<float> out(rows, 0.0f);
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < cols / 16; ++g) {
                    const float sc = (h_slot[soff + r * (cols / 16) + g] == 0x38u) ? 1.0f : 0.5f;
                    double gs = 0.0;
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint8_t b = h_slot[doff + r * (cols / 2) + g * 8 + j];
                        gs += kE2M1[b & 0xFu] * x[g * 16 + 2 * j];
                        gs += kE2M1[b >> 4] * x[g * 16 + 2 * j + 1];
                    }
                    acc += gs * sc;
                }
                out[r] = static_cast<float>(acc * s2);
            }
            return out;
        };
        auto g_ref = matvec_nvfp4(g_data_off, g_sc_off, meta.gate_weight_scale2, I, H, h_x);
        auto u_ref = matvec_nvfp4(u_data_off, u_sc_off, meta.up_weight_scale2, I, H, h_x);
        std::vector<float> inter_ref(I);
        for (uint32_t i = 0; i < I; ++i) inter_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        auto out_ref = matvec_nvfp4(d_data_off, d_sc_off, meta.down_weight_scale2 * rw, H, I, inter_ref);

        auto* d_slot = static_cast<uint8_t*>(vram.alloc(slot_bytes, 256));
        auto* d_ptrs = static_cast<const uint8_t**>(vram.alloc(sizeof(void*), 256));
        auto* d_rw = static_cast<float*>(vram.alloc(sizeof(float), 256));
        auto* d_x = static_cast<float*>(vram.alloc(H * 4, 256));
        auto* d_inter = static_cast<float*>(vram.alloc(I * 4, 256));
        auto* d_out = static_cast<float*>(vram.alloc(H * 4, 256));
        const uint8_t* ptr_host = d_slot;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slot, h_slot.data(), slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs, &ptr_host, sizeof(void*), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw, &rw, sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_topk(d_ptrs, d_rw, d_x, d_inter, d_out, 1, H, I,
                                                   g_data_off, g_sc_off, u_data_off, u_sc_off,
                                                   d_data_off, d_sc_off, meta_off, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_out(H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_out.data(), d_out, H * 4, err), err.c_str());
        float max_err = 0.0f;
        for (uint32_t i = 0; i < H; ++i) max_err = std::max(max_err, std::fabs(got_out[i] - out_ref[i]));
        EXTENSA_ASSERT_MSG(max_err < 1e-4f, "nvfp4_experts_topk parity failed");

        // Also verify AVX2 CPU NVFP4 pool matches GPU & exact CPU FP64 reference!
        ops::CpuNvfp4Pool cpu_pool;
        cpu_pool.init(4);
        const uint8_t* h_ptr = h_slot.data();
        std::vector<float> cpu_out(H, 0.0f);
        cpu_pool.run_experts(&h_ptr, &rw, 1, h_x.data(), cpu_out.data(), H, I,
                             g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
        float max_cpu_err = 0.0f;
        float max_cpu_rel = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            const float d = std::fabs(cpu_out[i] - out_ref[i]);
            max_cpu_err = std::max(max_cpu_err, d);
            max_cpu_rel = std::max(max_cpu_rel, d / std::max(1.0f, std::fabs(out_ref[i])));
        }
        std::printf("  [debug] cpu_nvfp4: ref[0]=%.4f cpu[0]=%.4f ref[1]=%.4f cpu[1]=%.4f max_abs=%.4f max_rel=%.4f\n",
                    out_ref[0], cpu_out[0], out_ref[1], cpu_out[1], max_cpu_err, max_cpu_rel);
        EXTENSA_ASSERT_MSG(max_cpu_rel < 0.05f, "cpu_nvfp4 AVX2 parity failed");
        std::printf("[PASS] nvfp4_experts_topk (gpu_err=%.2e, cpu_avx2_rel=%.4f)\n", max_err, max_cpu_rel);
    }

    // 4. PLE n-gram hash EOS-cut & XOR structure test
    {
        PleTableStore ple{};
        ple.layer_multipliers = {1000003ll, 2000003ll, 3000017ll};
        for (uint32_t h = 0; h < 16; ++h) {
            ple.head_vocab_sizes[h] = 1000003ll + h * 10;
            ple.head_offsets[h] = h * 2000000ll;
        }
        uint64_t r1[16], r2[16];
        // EOS (248044) at prev1 must cut prev2 as well!
        compute_ple_row_ids(42, 248044, 999, ple, r1);
        compute_ple_row_ids(42, -1, -1, ple, r2);
        for (uint32_t h = 0; h < 16; ++h) EXTENSA_ASSERT(r1[h] == r2[h]);
        std::printf("[PASS] ple_ngram_hash (EOS forward cut verified)\n");
    }

    // 5. QSA MQA sparse indexer top-K block selector + tail cell inclusion test
    {
        constexpr uint32_t kBlocks = 10;
        constexpr uint32_t kSeqLen = 42;  // 10 completed blocks (0..39) + 2 tail cells (40, 41)
        constexpr int32_t kBudget = 16;   // need_blocks = (16 - 2) / 4 = 3 blocks -> 12 + 2 = 14 cells
        std::vector<float> h_pooled(kBlocks * 128, 0.0f);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            // Make blocks 2, 7, 9 have the highest alignment with q (all ones on dim 64..127 unrotated!)
            const float val = (b == 2) ? 5.0f : (b == 7) ? 8.0f : (b == 9) ? 6.0f : (0.1f * static_cast<float>(b));
            for (uint32_t d = 64; d < 128; ++d) h_pooled[b * 128 + d] = val;
        }
        std::vector<float> h_q(4 * 128, 0.0f), h_qln(128, 1.0f);
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t d = 64; d < 128; ++d) h_q[h * 128 + d] = 1.0f;
        }

        auto* d_pooled = static_cast<float*>(vram.alloc(h_pooled.size() * 4, 256));
        auto* d_q = static_cast<float*>(vram.alloc(h_q.size() * 4, 256));
        auto* d_qln = static_cast<float*>(vram.alloc(h_qln.size() * 4, 256));
        auto* d_scores = static_cast<float*>(vram.alloc((kBlocks + 1024) * 4, 256));
        auto* d_cells = static_cast<int32_t*>(vram.alloc(64 * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pooled, h_pooled.data(), h_pooled.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(d_q, d_qln, d_pooled, d_scores, d_cells,
                                                       kSeqLen - 1, kBudget, 4, 128, 64, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        int32_t got[14]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got, d_cells, sizeof(got), err), err.c_str());
        // Selected blocks 2, 7, 9 in ascending order + tail cells 40, 41
        const int32_t expected[14] = {8, 9, 10, 11, 28, 29, 30, 31, 36, 37, 38, 39, 40, 41};
        for (int i = 0; i < 14; ++i) {
            EXTENSA_ASSERT_MSG(got[i] == expected[i], "qsa_indexer_select mismatch");
        }
        // Verify batched qsa_indexer_select_window matches single-token bit-for-bit across B=4 tokens!
        constexpr uint32_t kWinB = 4;
        std::vector<float> h_q_win(kWinB * 512, 0.0f);
        for (uint32_t t = 0; t < kWinB; ++t) {
            std::memcpy(h_q_win.data() + t * 512, h_q.data(), 4 * 128 * sizeof(float));
        }
        auto* d_q_win = static_cast<float*>(vram.alloc(h_q_win.size() * 4, 256));
        auto* d_sc_win = static_cast<float*>(vram.alloc(kWinB * 32 * 4, 256));
        auto* d_c_win = static_cast<int32_t*>(vram.alloc(kWinB * kBudget * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q_win, h_q_win.data(), h_q_win.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(d_q_win, 512, d_qln, d_pooled, d_sc_win, 32, d_c_win,
                                                              kSeqLen - static_cast<int32_t>(kWinB), kWinB, kBudget,
                                                              4, 128, 64, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> h_c_win(kWinB * kBudget, -1);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_c_win.data(), d_c_win, h_c_win.size() * 4, err), err.c_str());
        for (int i = 0; i < 14; ++i) {
            EXTENSA_ASSERT_MSG(h_c_win[(kWinB - 1) * kBudget + i] == expected[i], "qsa_indexer_select_window mismatch");
        }
        std::printf("[PASS] qsa_indexer_select + select_window (exact top-K blocks + tail cells)\n");
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase4_dflash2_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    // 1. Test batched weight-reuse FP8 GEMV (B=7) against single-row gemv_fp8
    {
        constexpr uint32_t R = 1024, C = 256, B = 7;
        std::vector<uint16_t> h_w_bf16(R * C);
        std::vector<float> h_x(B * C);
        for (size_t i = 0; i < h_w_bf16.size(); ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.013f) * 0.7f;
            h_w_bf16[i] = f32_to_bf16(v);
        }
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = std::cos(static_cast<float>(i) * 0.029f) * 0.5f;
        }
        auto* d_w_bf16 = static_cast<uint16_t*>(vram.alloc(h_w_bf16.size() * 2, 256));
        ops::Fp8Matrix w{static_cast<uint8_t*>(vram.alloc(R * C, 256)),
                         static_cast<float*>(vram.alloc(R * 4, 256)), R, C};
        auto* d_x = static_cast<float*>(vram.alloc(h_x.size() * 4, 256));
        auto* d_y_batch = static_cast<float*>(vram.alloc(B * R * 4, 256));
        auto* d_y_ref = static_cast<float*>(vram.alloc(B * R * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16, w.data, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(w, d_x, d_y_batch, B, nullptr, err), err.c_str());
        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT_MSG(ops::gemv_fp8(w, d_x + b * C, d_y_ref + b * R, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_yb(B * R), h_yr(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_yb.data(), d_y_batch, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_yr.data(), d_y_ref, B * R * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_yb.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_yb[i] - h_yr[i]));
        EXTENSA_ASSERT(max_diff < 0.08f);
        std::printf("[PASS] gemv_fp8_batch TC (B=%u, max_diff=%.2e)\n", B, max_diff);
    }

    // 2. Test DFlash2 dyn_conv2 against exact CPU formula
    {
        constexpr uint32_t T = 8, H = 256, G = 16, GROUPS = H / G, LD = 4 * GROUPS;
        std::vector<float> h_x(T * H), h_dyn(T * LD), h_base(2 * H), h_out(T * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.1f);
        for (size_t i = 0; i < h_dyn.size(); ++i) h_dyn[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.25f;
        for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = 0.5f + 0.1f * std::sin(static_cast<float>(i));

        auto* d_x = static_cast<float*>(vram.alloc(h_x.size() * 4, 256));
        auto* d_dyn = static_cast<float*>(vram.alloc(h_dyn.size() * 4, 256));
        auto* d_base = static_cast<float*>(vram.alloc(h_base.size() * 4, 256));
        auto* d_out = static_cast<float*>(vram.alloc(h_out.size() * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dyn, h_dyn.data(), h_dyn.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_base, h_base.data(), h_base.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_x, d_dyn, LD, d_base, d_out, T, H, G, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_out, h_out.size() * 4, err), err.c_str());

        float max_diff = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c / G;
                float ref = (h_base[c] + h_dyn[t * LD + g]) * h_x[t * H + c];
                if (t > 0) ref += (h_base[H + c] + h_dyn[t * LD + GROUPS + g]) * h_x[(t - 1) * H + c];
                max_diff = std::max(max_diff, std::fabs(h_out[t * H + c] - ref));
            }
        }
        EXTENSA_ASSERT(max_diff < 1e-5f);
        std::printf("[PASS] dflash2_dyn_conv2 (max_diff=%.2e)\n", max_diff);
    }

    // 2b. copy_bytes_kernel: byte-exact device<->mapped-pinned copies (verify-path small transfers, EXTENSA_ZC_SMALL)
    {
        constexpr uint32_t N = 12288u;
        void* h_pin = nullptr;
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_small(h_pin, 2u * N, err), err.c_str());
        void* d_map = nullptr;
        if (!cuda_host_device_pointer(h_pin, d_map)) {
            std::printf("[SKIP] copy_bytes_kernel (pinned memory not mapped)\n");
        } else {
            auto* h = static_cast<uint8_t*>(h_pin);
            for (uint32_t i = 0; i < N; ++i) h[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
            std::memset(h + N, 0, N);
            auto* d_buf = static_cast<uint8_t*>(vram.alloc(N, 256));
            EXTENSA_ASSERT_MSG(dflash2_kernels::copy_bytes_kernel(d_buf, d_map, N, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::copy_bytes_kernel(static_cast<uint8_t*>(d_map) + N, d_buf, N, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(h, h + N, N) == 0);
            EXTENSA_ASSERT(!dflash2_kernels::copy_bytes_kernel(d_buf, d_map, 20u, nullptr, err));
            std::printf("[PASS] dflash2_copy_bytes_kernel (mapped pinned round trip, %u B)\n", N);
        }
        cuda_free_pinned_small(h_pin);
    }

    // 3. Test DFlash2 topk_logprobs + CPU bilinear candidate path selector
    {
        constexpr uint32_t ROWS = 2, V = 4096, K = 16, RANK = 32;
        std::vector<float> h_logits(ROWS * V, -5.0f);
        h_logits[0 * V + 100] = 3.0f;
        h_logits[0 * V + 200] = 2.5f;
        h_logits[1 * V + 300] = 4.0f;
        h_logits[1 * V + 400] = 3.8f;

        auto* d_logits = static_cast<float*>(vram.alloc(h_logits.size() * 4, 256));
        auto* d_scratch = static_cast<float*>(vram.alloc(dflash2_kernels::topk_logprobs_scratch_floats(ROWS, V, K) * 4, 256));
        auto* d_ids = static_cast<int32_t*>(vram.alloc(ROWS * K * 4, 256));
        auto* d_lp = static_cast<float*>(vram.alloc(ROWS * K * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::topk_logprobs(d_logits, ROWS, V, K, d_scratch, d_ids, d_lp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<int32_t> ids(ROWS * K);
        std::vector<float> lp(ROWS * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ids.data(), d_ids, ids.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(lp.data(), d_lp, lp.size() * 4, err), err.c_str());
        EXTENSA_ASSERT(ids[0] == 100 && ids[1] == 200);
        EXTENSA_ASSERT(ids[K + 0] == 300 && ids[K + 1] == 400);

        // Verify bilinear path selector flips row 0 pick from 100 -> 200 when pred[anchor]*h*succ[200] > 1.0
        std::vector<uint16_t> pred(V * RANK, f32_to_bf16(0.0f));
        std::vector<uint16_t> succ(V * RANK, f32_to_bf16(0.0f));
        std::vector<float> sel_h(ROWS * RANK, 0.0f);
        const int32_t anchor = 7;
        pred[anchor * RANK + 0] = f32_to_bf16(1.0f);
        sel_h[0 * RANK + 0] = 2.0f;
        succ[200 * RANK + 0] = f32_to_bf16(1.0f);  // bonus +2.0 -> beats 100!
        pred[200 * RANK + 1] = f32_to_bf16(1.0f);
        sel_h[1 * RANK + 1] = 2.0f;
        succ[400 * RANK + 1] = f32_to_bf16(1.0f);  // bonus +2.0 -> beats 300!

        int32_t out_path[ROWS]{};
        dflash2_select_candidate_path_cpu(ids.data(), lp.data(), sel_h.data(),
                                          pred.data(), succ.data(), anchor, ROWS, K, RANK, out_path);
        EXTENSA_ASSERT(out_path[0] == 200 && out_path[1] == 400);
        std::printf("[PASS] dflash2_topk_logprobs + candidate_path_cpu\n");
    }

    // 4. Test nvfp4_experts_batch_grouped TC against exact nvfp4_experts_topk reference!
    {
        constexpr uint32_t H = 256, INTER = 128, B = 6;
        constexpr uint64_t g_data_off = 0;
        constexpr uint64_t g_scale_off = static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t u_data_off = g_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t u_scale_off = u_data_off + static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t d_data_off = u_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t d_scale_off = d_data_off + static_cast<uint64_t>(H) * (INTER / 2);
        constexpr uint64_t meta_off = align_up(d_scale_off + static_cast<uint64_t>(H) * (INTER / 16), 256);
        constexpr uint64_t slot_bytes = meta_off + sizeof(ExpertMeta);

        std::vector<uint8_t> h_slot(slot_bytes, 0);
        for (uint64_t i = 0; i < meta_off; ++i) {
            h_slot[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x77u);
        }
        // Valid FP8 scales (0x38 = 1.0f, 0x34 = 0.75f)
        for (uint64_t i = g_scale_off; i < u_data_off; ++i) h_slot[i] = 0x38u;
        for (uint64_t i = u_scale_off; i < d_data_off; ++i) h_slot[i] = 0x34u;
        for (uint64_t i = d_scale_off; i < meta_off; ++i) h_slot[i] = 0x38u;
        ExpertMeta meta{1.0f, 0.25f, 1.0f, 0.25f, 1.0f, 0.25f, {}};
        std::memcpy(h_slot.data() + meta_off, &meta, sizeof(meta));

        std::vector<float> h_x(B * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.6f;

        auto* d_slot = static_cast<uint8_t*>(vram.alloc(slot_bytes, 256));
        auto* d_x = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_inter = static_cast<float*>(vram.alloc(B * INTER * 4, 256));
        auto* d_out_grp = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_out_ref = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_uslots = static_cast<const uint8_t**>(vram.alloc(64, 256));
        auto* d_uoff = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ucnt = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ptok = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_pw = static_cast<float*>(vram.alloc(64, 256));

        const uint8_t* h_uslots[1] = {d_slot};
        uint32_t h_uoff[1] = {0}, h_ucnt[1] = {B};
        uint32_t h_ptok[B] = {0, 1, 2, 3, 4, 5};
        float h_pw[B] = {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slot, h_slot.data(), slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, h_uslots, sizeof(h_uslots), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff, sizeof(h_uoff), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt, sizeof(h_ucnt), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok, sizeof(h_ptok), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw, sizeof(h_pw), err), err.c_str());

        auto* d_xf16_grp = static_cast<uint16_t*>(vram.alloc(B * H * 2, 256));
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
            d_uslots, d_uoff, d_ucnt, 1, d_ptok, d_pw, d_x, d_inter, d_out_grp, B, H, INTER,
            g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off,
            nullptr, err, true, d_xf16_grp, false), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_topk(
                d_uslots, d_pw + b, d_x + b * H, d_inter, d_out_ref + b * H, 1, H, INTER,
                g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_og(B * H), h_or(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_og.data(), d_out_grp, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, B * H * 4, err), err.c_str());
        float max_diff = 0.0f, max_ref = 1e-6f;
        for (size_t i = 0; i < h_og.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_og[i] - h_or[i]));
            max_ref = std::max(max_ref, std::fabs(h_or[i]));
        }
        std::printf("[PASS] nvfp4_experts_batch_grouped TC (B=%u, max_diff=%.2e, rel=%.4f)\n", B, max_diff, max_diff / max_ref);
        EXTENSA_ASSERT(max_diff / max_ref < 0.03f);
    }

    // 5. Exact dual-PRMT E2M1->int8 LUT across all 16 nibble codes (int8 = 2x e2m1 magnitude).
    {
        int32_t lut32[32] = {};
        EXTENSA_ASSERT_MSG(ops::fp4_i8_lut_sm61_check(lut32, nullptr, err), err.c_str());
        const int32_t expect[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (uint32_t c = 0; c < 16u; ++c) {
            for (uint32_t w = 0; w < 2u; ++w) {
                const int32_t word = lut32[c * 2u + w];
                for (uint32_t byte = 0; byte < 4u; ++byte) {
                    const int32_t got = (word >> (byte * 8)) & 0xFF;
                    const int32_t ref = expect[c] & 0xFF;
                    EXTENSA_ASSERT(got == ref);
                }
            }
        }
        std::printf("[PASS] fp4x8_to_i8x2 dual-PRMT LUT (16/16 E2M1 codes exact, sign + magnitude)\n");
    }

    // 6. nvfp4_experts_batch_grouped_q8 (sm_61 B2 dp4a path) vs exact nvfp4_experts_topk reference.
    //    Two int8 activation quantizations (x per-32 + inter per-16) -> tolerance 0.06.
    {
        constexpr uint32_t H = 256, INTER = 128, B = 6;
        constexpr uint64_t g_data_off = 0;
        constexpr uint64_t g_scale_off = static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t u_data_off = g_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t u_scale_off = u_data_off + static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t d_data_off = u_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t d_scale_off = d_data_off + static_cast<uint64_t>(H) * (INTER / 2);
        constexpr uint64_t meta_off = align_up(d_scale_off + static_cast<uint64_t>(H) * (INTER / 16), 256);
        constexpr uint64_t slot_bytes = meta_off + sizeof(ExpertMeta);

        std::vector<uint8_t> h_slot(slot_bytes, 0);
        for (uint64_t i = 0; i < meta_off; ++i) {
            h_slot[i] = static_cast<uint8_t>((i * 53u + 29u) & 0x77u);
        }
        for (uint64_t i = g_scale_off; i < u_data_off; ++i) h_slot[i] = 0x38u;
        for (uint64_t i = u_scale_off; i < d_data_off; ++i) h_slot[i] = 0x34u;
        for (uint64_t i = d_scale_off; i < meta_off; ++i) h_slot[i] = 0x38u;
        ExpertMeta meta{1.0f, 0.25f, 1.0f, 0.25f, 1.0f, 0.25f, {}};
        std::memcpy(h_slot.data() + meta_off, &meta, sizeof(meta));

        std::vector<float> h_x(B * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.041f) * 0.8f;

        auto* d_slot = static_cast<uint8_t*>(vram.alloc(slot_bytes, 256));
        auto* d_x = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_out_grp = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_out_ref = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_uslots = static_cast<const uint8_t**>(vram.alloc(64, 256));
        auto* d_uoff = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ucnt = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ptok = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_pw = static_cast<float*>(vram.alloc(64, 256));
        auto* d_x_q8 = static_cast<uint8_t*>(vram.alloc(B * H + 256, 256));
        auto* d_x_sc = static_cast<float*>(vram.alloc(B * (H / 32) * 4 + 256, 256));
        auto* d_inter_q8 = static_cast<uint8_t*>(vram.alloc(B * INTER + 256, 256));
        auto* d_inter_sc = static_cast<float*>(vram.alloc(B * (INTER / 16) * 4 + 256, 256));
        auto* d_inter_ref = static_cast<float*>(vram.alloc(B * INTER * 4, 256));

        const uint8_t* h_uslots[1] = {d_slot};
        uint32_t h_uoff[1] = {0}, h_ucnt[1] = {B};
        uint32_t h_ptok[B] = {0, 1, 2, 3, 4, 5};
        float h_pw[B] = {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slot, h_slot.data(), slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, h_uslots, sizeof(h_uslots), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff, sizeof(h_uoff), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt, sizeof(h_ucnt), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok, sizeof(h_ptok), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw, sizeof(h_pw), err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_q8(
            d_uslots, d_uoff, d_ucnt, 1, d_ptok, d_pw, d_x, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc,
            d_out_grp, B, H, INTER,
            g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off,
            nullptr, err, true, false), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_topk(
                d_uslots, d_pw + b, d_x + b * H, d_inter_ref, d_out_ref + b * H, 1, H, INTER,
                g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_og(B * H), h_or(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_og.data(), d_out_grp, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, B * H * 4, err), err.c_str());
        float max_diff = 0.0f, max_ref = 1e-6f;
        for (size_t i = 0; i < h_og.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_og[i] - h_or[i]));
            max_ref = std::max(max_ref, std::fabs(h_or[i]));
        }
        std::printf("[PASS] nvfp4_experts_batch_grouped_q8 dp4a (B=%u, max_diff=%.2e, rel=%.4f)\n",
                    B, max_diff, max_diff / max_ref);
        EXTENSA_ASSERT(max_diff / max_ref < 0.06f);

        // EXTENSA_MOE_DET: the same expert three times (weights x1, x0.5, x0.25 of h_pw) through the int64 accumulator.
        // Result must be bitwise equal for two orders of the unique list and match 1.75 x the float path.
        {
            // The 32 MiB test arena is full here: one scratch allocation outside it, carved up (32 KiB, freed never).
            void* scratch = nullptr;
            EXTENSA_ASSERT_MSG(cuda_malloc_dev(&scratch, 32u << 10, err), err.c_str());
            auto* sb = static_cast<uint8_t*>(scratch);
            auto* d_acc = reinterpret_cast<unsigned long long*>(sb);                 // 12 KiB
            auto* d_out_det = reinterpret_cast<float*>(sb + (12u << 10));            // 6 KiB
            auto* d_uslots3 = reinterpret_cast<const uint8_t**>(sb + (18u << 10));
            auto* d_uoff3 = reinterpret_cast<uint32_t*>(sb + (19u << 10));
            auto* d_ucnt3 = reinterpret_cast<uint32_t*>(sb + (20u << 10));
            auto* d_ptok3 = reinterpret_cast<uint32_t*>(sb + (21u << 10));
            auto* d_pw3 = reinterpret_cast<float*>(sb + (22u << 10));
            auto* d_iq8_3 = sb + (24u << 10);                                        // 18 pairs x INTER
            auto* d_isc_3 = reinterpret_cast<float*>(sb + (28u << 10));              // 18 pairs x INTER / 16
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_acc, B * H * 8, nullptr, err), err.c_str());
            const float scale[3] = {1.0f, 0.5f, 0.25f};
            std::vector<std::vector<float>> outs;
            const uint32_t orders[2][3] = {{0u, 1u, 2u}, {2u, 0u, 1u}};
            for (const auto& ord : orders) {
                const uint8_t* us[3] = {d_slot, d_slot, d_slot};
                uint32_t uo[3], uc[3] = {B, B, B}, pt[3 * B];
                float pw[3 * B];
                for (uint32_t u = 0; u < 3u; ++u) {
                    uo[u] = u * B;
                    for (uint32_t b = 0; b < B; ++b) {
                        pt[u * B + b] = b;
                        pw[u * B + b] = h_pw[b] * scale[ord[u]];
                    }
                }
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots3, us, sizeof(us), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff3, uo, sizeof(uo), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt3, uc, sizeof(uc), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok3, pt, sizeof(pt), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw3, pw, sizeof(pw), err), err.c_str());
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_q8(
                    d_uslots3, d_uoff3, d_ucnt3, 3, d_ptok3, d_pw3, d_x, d_x_q8, d_x_sc, d_iq8_3, d_isc_3,
                    d_out_det, B, H, INTER,
                    g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off,
                    nullptr, err, true, false, nullptr, 0.0f, 0.0f, d_acc), err.c_str());
                EXTENSA_ASSERT_MSG(ops::moe_det_flush(d_acc, d_out_det, B * H, nullptr, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                outs.emplace_back(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(outs.back().data(), d_out_det, B * H * 4, err), err.c_str());
            }
            EXTENSA_ASSERT(std::memcmp(outs[0].data(), outs[1].data(), B * H * 4) == 0);
            float det_diff = 0.0f;
            for (size_t i = 0; i < h_og.size(); ++i) det_diff = std::max(det_diff, std::fabs(outs[0][i] - 1.75f * h_og[i]));
            std::printf("[PASS] nvfp4_experts_batch_grouped_q8 det accumulator (order-independent, max_diff vs float %.2e)\n",
                        det_diff);
            EXTENSA_ASSERT(det_diff / max_ref < 1e-5f);
        }
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase6_kernels() {
    using namespace extensa;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    // 1. Four-over-Six NVFP4 quantization + Blackwell W4A16 gemv_nvfp4_batch
    {
        constexpr uint32_t R = 512, C = 512, B = 6;
        std::vector<float> h_w(R * C), h_x(B * C);
        std::vector<uint16_t> h_w_bf16(R * C);
        for (uint32_t i = 0; i < R * C; ++i) {
            h_w[i] = std::sin(static_cast<float>(i) * 0.0137f) * 1.4f;
            uint32_t bits;
            std::memcpy(&bits, &h_w[i], 4);
            h_w_bf16[i] = static_cast<uint16_t>(bits >> 16);
        }
        for (uint32_t i = 0; i < B * C; ++i) h_x[i] = std::cos(static_cast<float>(i) * 0.0191f);

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4));
        auto* d_y = static_cast<float*>(arena.alloc(B * R * 4));
        ops::Nvfp4Matrix w_nv;
        w_nv.rows = R;
        w_nv.cols = C;
        w_nv.data = static_cast<uint8_t*>(arena.alloc(R * (C / 2)));
        w_nv.group_scales = static_cast<uint8_t*>(arena.alloc(R * (C / 16)));
        w_nv.row_scales = static_cast<float*>(arena.alloc(R * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_w_bf16.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_bf16, w_nv.data, w_nv.group_scales, w_nv.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(w_nv, d_x, d_y, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_y(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y.data(), d_y, B * R * 4, err), err.c_str());

        double dot = 0.0, n_ref = 0.0, n_got = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float ref = 0.0f;
                for (uint32_t c = 0; c < C; ++c) ref += h_w[r * C + c] * h_x[b * C + c];
                const float got = h_y[b * R + r];
                dot += static_cast<double>(ref) * got;
                n_ref += static_cast<double>(ref) * ref;
                n_got += static_cast<double>(got) * got;
            }
        }
        const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
        std::printf("[PASS] nvfp4_46_quant + gemv_nvfp4_batch TC (B=%u, cos=%.5f)\n", B, cos_sim);
        EXTENSA_ASSERT(cos_sim > 0.995);
    }

    // 2. Fused Split-K Hyper-Connection Read (hc_read_fused_fp8_batch vs 4-kernel reference)
    {
        constexpr uint32_t B = 6, H = 2048, HC = 4, SD = H * HC, LR = 256;
        std::vector<uint16_t> h_down_bf16(LR * SD), h_up_bf16(SD * LR);
        std::vector<float> h_xn(B * SD);
        auto to_bf16 = [](float v) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            return static_cast<uint16_t>(bits >> 16);
        };
        for (size_t i = 0; i < h_down_bf16.size(); ++i) h_down_bf16[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0073f) * 0.25f);
        for (size_t i = 0; i < h_up_bf16.size(); ++i) h_up_bf16[i] = to_bf16(std::cos(static_cast<float>(i) * 0.0097f) * 0.25f);
        for (size_t i = 0; i < h_xn.size(); ++i) h_xn[i] = std::sin(static_cast<float>(i) * 0.0113f);

        auto* d_tmp_bf16 = static_cast<uint16_t*>(arena.alloc(SD * LR * 2));
        ops::Fp8Matrix m_down, m_up;
        m_down.rows = LR; m_down.cols = SD;
        m_down.data = static_cast<uint8_t*>(arena.alloc(LR * SD));
        m_down.row_scales = static_cast<float*>(arena.alloc(LR * 4));
        m_up.rows = SD; m_up.cols = LR;
        m_up.data = static_cast<uint8_t*>(arena.alloc(SD * LR));
        m_up.row_scales = static_cast<float*>(arena.alloc(SD * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_down_bf16.data(), LR * SD * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp_bf16, m_down.data, m_down.row_scales, LR, SD, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_up_bf16.data(), SD * LR * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp_bf16, m_up.data, m_up.row_scales, SD, LR, err), err.c_str());

        auto* d_xn = static_cast<float*>(arena.alloc(B * SD * 4));
        auto* d_lo = static_cast<float*>(arena.alloc(B * LR * 4));
        auto* d_gate = static_cast<float*>(arena.alloc(B * SD * 4));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_mix_fused = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_splitk = static_cast<float*>(arena.alloc(8 * B * LR * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), B * SD * 4, err), err.c_str());

        // Reference 4-kernel path
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_down, d_xn, d_lo, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_up, d_lo, d_gate, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_pre_gated_mix(d_xn, d_gate, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        // Fused Split-K 2-kernel path
        EXTENSA_ASSERT_MSG(ops::hc_read_fused_fp8_batch(m_down, m_up, d_xn, d_splitk, d_mix_fused, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_ref(B * H), h_fus(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_mix_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fus.data(), d_mix_fused, B * H * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_fus[i]));
        std::printf("[PASS] hc_read_fused_fp8_batch Split-K TC (B=%u, max_diff=%.2e)\n", B, max_diff);
        EXTENSA_ASSERT(max_diff < 5e-3f);

        // Also test Q6_32 4-way Split-K hc.down + 2-tile 64-block hc.up fused kernel!
        ops::Q6Matrix m_down_q6;
        m_down_q6.rows = LR;
        m_down_q6.cols = SD;
        m_down_q6.blocks = static_cast<uint8_t*>(arena.alloc(m_down_q6.row_bytes() * LR));
        m_down_q6.row_scales = static_cast<float*>(arena.alloc(LR * 4));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_down_bf16.data(), LR * SD * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_tmp_bf16, m_down_q6.blocks, m_down_q6.row_scales, LR, SD, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(m_down_q6, d_xn, d_lo, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_up, d_lo, d_gate, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_pre_gated_mix(d_xn, d_gate, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(m_down_q6, m_up, d_xn, d_splitk, d_mix_fused, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_mix_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fus.data(), d_mix_fused, B * H * 4, err), err.c_str());
        float q6_hc_diff = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) q6_hc_diff = std::max(q6_hc_diff, std::fabs(h_ref[i] - h_fus[i]));
        std::printf("[PASS] hc_read_fused_q6_fp8_batch 4-SK Q6 + 2-tile up (B=%u, max_diff=%.2e)\n", B, q6_hc_diff);
        EXTENSA_ASSERT(q6_hc_diff < 5e-3f);
    }

    // 3. Fused Shared Expert FP8 TC (shared_expert_fused_fp8_batch vs 5-kernel reference)
    {
        constexpr uint32_t B = 6, H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        std::vector<float> h_x(B * H);
        auto to_bf16 = [](float v) {
            uint32_t bits; std::memcpy(&bits, &v, 4); return static_cast<uint16_t>(bits >> 16);
        };
        for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0053f) * 0.25f);
        for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = to_bf16(std::cos(static_cast<float>(i) * 0.0071f) * 0.25f);
        for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0093f) * 0.25f);
        for (size_t i = 0; i < h_eg.size(); ++i) h_eg[i] = to_bf16(std::cos(static_cast<float>(i) * 0.013f) * 0.5f);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.017f);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(H * INTER * 2));
        ops::Fp8Matrix mg{nullptr, nullptr, INTER, H}, mu{nullptr, nullptr, INTER, H}, md{nullptr, nullptr, H, INTER};
        mg.data = static_cast<uint8_t*>(arena.alloc(INTER * H)); mg.row_scales = static_cast<float*>(arena.alloc(INTER * 4));
        mu.data = static_cast<uint8_t*>(arena.alloc(INTER * H)); mu.row_scales = static_cast<float*>(arena.alloc(INTER * 4));
        md.data = static_cast<uint8_t*>(arena.alloc(H * INTER)); md.row_scales = static_cast<float*>(arena.alloc(H * 4));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mg.data, mg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mu.data, mu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, md.data, md.row_scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        auto* d_x = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(B * H * 2));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(B * INTER * 2));
        auto* d_tg = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_tu = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_ti = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_out_ref = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_out_fus = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(B * 4));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(B * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mg, d_x, d_tg, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mu, d_x, d_tu, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(md, d_ti, d_out_ref, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
            mg, mu, md, d_eg, d_x, d_xf16, d_if16, d_out_fus, d_gs_fus, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_or(B * H), h_of(B * H), h_gr(B), h_gf(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_fus, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());
        float max_od = 0.0f, max_or = 1e-6f, max_gd = 0.0f;
        for (size_t i = 0; i < h_or.size(); ++i) {
            max_od = std::max(max_od, std::fabs(h_or[i] - h_of[i]));
            max_or = std::max(max_or, std::fabs(h_or[i]));
        }
        for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));
        std::printf("[PASS] shared_expert_fused_fp8_batch TC (B=%u, rel_out=%.5f, gate_diff=%.2e)\n", B, max_od / max_or, max_gd);
        EXTENSA_ASSERT(max_od / max_or < 1e-3f && max_gd < 1e-3f);
    }

    // 4. ReplaySSM single-launch 4-CTA/head gdn_commit_all_layers vs sequential gdn_recurrent_window (bitwise FP32!)
    {
        constexpr uint32_t NL = 2, HV = 4, HK = 2, S = 128, W = 8, ACC = 5;
        constexpr uint32_t KEY_DIM = HK * S, QKV_DIM = 2 * KEY_DIM + HV * S;
        const uint64_t layer_floats = static_cast<uint64_t>(HV) * S * S;
        std::vector<float> h_st(NL * layer_floats), h_qkv(NL * W * QKV_DIM), h_gate(NL * W * HV), h_beta(NL * W * HV);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = std::sin(static_cast<float>(i) * 0.011f) * 0.2f;
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.3f;
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = -0.1f - 0.05f * static_cast<float>(i % 7);
        for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.25f + 0.05f * static_cast<float>(i % 5);

        auto* d_st_ref = static_cast<float*>(arena.alloc(h_st.size() * 4, 256));
        auto* d_st_all = static_cast<float*>(arena.alloc(h_st.size() * 4, 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(h_qkv.size() * 4, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(h_gate.size() * 4, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(h_beta.size() * 4, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st.data(), h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_all, h_st.data(), h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * 4, err), err.c_str());

        for (uint32_t g = 0; g < NL; ++g) {
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gdn_recurrent_window(
                d_st_ref + g * layer_floats, d_qkv + g * W * QKV_DIM, d_gate + g * W * HV, d_beta + g * W * HV,
                nullptr, ACC, QKV_DIM, KEY_DIM, HK, HV, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gdn_commit_all_layers(
            d_st_all, layer_floats, d_qkv, d_gate, d_beta, NL, W, ACC, QKV_DIM, KEY_DIM, HK, HV, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> out_ref(h_st.size()), out_all(h_st.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ref.data(), d_st_ref, h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_all.data(), d_st_all, h_st.size() * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_all[i]));
        std::printf("[PASS] gdn_commit_all_layers 4-CTA/head FP32 (NL=%u, ACC=%u, max_diff=%.2e)\n", NL, ACC, max_diff);
        EXTENSA_ASSERT(max_diff < 1e-6f);
    }

    // 5. CpuNvfp4Pool::run_grouped_misses (Bias-12 unsigned-LUT + 4-row ILP + 2-row multi-token) vs GPU TC reference!
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        constexpr uint32_t B = 6, H = S::kHiddenSize, INTER = S::kMoeInter;
        constexpr uint32_t NUM_U = 3;
        std::vector<uint8_t> host_slots(NUM_U * S::kExpertSlotBytes, 0);
        for (uint32_t u = 0; u < NUM_U; ++u) {
            uint8_t* sl = host_slots.data() + static_cast<size_t>(u) * S::kExpertSlotBytes;
            for (size_t i = 0; i < S::kGateDataBytes; ++i) {
                const uint32_t h1 = static_cast<uint32_t>(i * 2654435761u + u * 40503u + 17u);
                const uint32_t h2 = static_cast<uint32_t>(i * 2246822519u + u * 65537u + 31u);
                sl[S::kGateDataOff + i] = static_cast<uint8_t>((h1 >> 16) & 0xFFu);
                sl[S::kUpDataOff + i] = static_cast<uint8_t>((h2 >> 16) & 0xFFu);
            }
            for (size_t i = 0; i < S::kDownDataBytes; ++i) {
                const uint32_t h3 = static_cast<uint32_t>(i * 3266489917u + u * 99991u + 53u);
                sl[S::kDownDataOff + i] = static_cast<uint8_t>((h3 >> 16) & 0xFFu);
            }
            std::memset(sl + S::kGateScaleOff, 0x38, S::kGateScaleBytes);  // FP8 E4M3 1.0
            std::memset(sl + S::kUpScaleOff, 0x38, S::kUpScaleBytes);
            std::memset(sl + S::kDownScaleOff, 0x38, S::kDownScaleBytes);
            models::qwen4_moe::ExpertMeta meta{};
            meta.gate_weight_scale2 = 0.08f;
            meta.up_weight_scale2 = 0.08f;
            meta.down_weight_scale2 = 0.08f;
            std::memcpy(sl + S::kMetaOff, &meta, sizeof(meta));
        }

        // Expert 0: cnt=1 (tests 4-row ILP); Expert 1: cnt=3 (tests 2-row multi-token); Expert 2: cnt=2
        const uint32_t u_off[NUM_U] = {0, 1, 4};
        const uint32_t u_cnt[NUM_U] = {1, 3, 2};
        const uint32_t p_tok[6] = {0, 1, 2, 3, 4, 5};
        const float p_w[6] = {0.4f, 0.3f, 0.5f, 0.25f, 0.6f, 0.35f};

        std::vector<float> h_x(B * H), h_cpu_out(B * H, 0.0f);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = std::sin(static_cast<float>(i) * 0.731f + 0.3f) * 0.8f;
        }

        const uint8_t* h_ptrs[NUM_U] = {
            host_slots.data(),
            host_slots.data() + S::kExpertSlotBytes,
            host_slots.data() + 2 * S::kExpertSlotBytes
        };

        ops::CpuNvfp4Pool pool;
        pool.init(8);
        pool.run_grouped_misses(h_ptrs, u_off, u_cnt, NUM_U, p_tok, p_w, h_x.data(), h_cpu_out.data(),
                                B, H, INTER, S::kGateDataOff, S::kGateScaleOff,
                                S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
        pool.shutdown();

        auto* d_slots_blob = static_cast<uint8_t*>(arena.alloc(host_slots.size(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots_blob, host_slots.data(), host_slots.size(), err), err.c_str());
        const uint8_t* d_ptrs_h[NUM_U] = {
            d_slots_blob, d_slots_blob + S::kExpertSlotBytes, d_slots_blob + 2 * S::kExpertSlotBytes
        };
        auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(NUM_U * 8, 256));
        auto* d_uoff = static_cast<uint32_t*>(arena.alloc(NUM_U * 4, 256));
        auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(NUM_U * 4, 256));
        auto* d_ptok = static_cast<uint32_t*>(arena.alloc(6 * 4, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(6 * 4, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * H * 4, 256));
        auto* d_inter = static_cast<float*>(arena.alloc(6 * INTER * 4, 256));
        auto* d_out = static_cast<float*>(arena.alloc(B * H * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs_h, NUM_U * 8, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, u_off, NUM_U * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, u_cnt, NUM_U * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, p_tok, 6 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, p_w, 6 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
            d_uslots, d_uoff, d_ucnt, NUM_U, d_ptok, d_pw, d_x, d_inter, d_out,
            B, H, INTER, S::kGateDataOff, S::kGateScaleOff,
            S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            nullptr, err, /*zero_out=*/true), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_gpu_out(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gpu_out.data(), d_out, B * H * 4, err), err.c_str());
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_gpu_out.size(); ++i) {
            const double d = h_cpu_out[i] - h_gpu_out[i];
            num += d * d;
            den += static_cast<double>(h_gpu_out[i]) * h_gpu_out[i];
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        std::printf("[PASS] cpu_nvfp4 Bias-12 + 4-row ILP grouped_misses (B=%u, rel_l2=%.4f)\n", B, rel_l2);
        EXTENSA_ASSERT(rel_l2 < 0.02);
    }

    // 6. Q6_32 quantizer + Blackwell TC gemv_q6 / gemv_q6_batch (small & large) + cuBLAS gemm_q6_batch vs BF16 & FP8!
    {
        arena.reset();
        auto to_bf16 = [](float v) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            return static_cast<uint16_t>(bits >> 16);
        };
        auto from_bf16 = [](uint16_t b) {
            uint32_t bits = static_cast<uint32_t>(b) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        constexpr uint32_t R = 2048, C = 1024, B = 6;
        std::vector<uint16_t> h_w_bf16(R * C);
        std::vector<float> h_w(R * C), h_x(B * C);
        for (size_t i = 0; i < h_w.size(); ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.0137f) * 0.4f +
                            std::cos(static_cast<float>(i) * 0.0311f) * 0.15f;
            h_w_bf16[i] = to_bf16(v);
            h_w[i] = from_bf16(h_w_bf16[i]);
        }
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.0193f);

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4, 256));
        auto* d_y_q6 = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_y_q6_b1 = static_cast<float*>(arena.alloc(R * 4, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_y_gemm = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_w_scr = static_cast<uint16_t*>(arena.alloc(R * C * 2, 256));
        auto* d_x_scr = static_cast<uint16_t*>(arena.alloc(B * C * 2, 256));

        ops::Q6Matrix mq6;
        mq6.rows = R; mq6.cols = C;
        mq6.blocks = static_cast<uint8_t*>(arena.alloc(mq6.data_bytes(), 256));
        mq6.row_scales = static_cast<float*>(arena.alloc(mq6.row_scale_bytes(), 256));

        ops::Fp8Matrix mfp8;
        mfp8.rows = R; mfp8.cols = C;
        mfp8.data = static_cast<uint8_t*>(arena.alloc(mfp8.data_bytes(), 256));
        mfp8.row_scales = static_cast<float*>(arena.alloc(mfp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(
            d_w_bf16, mq6.blocks, mq6.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16, mfp8.data, mfp8.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6(mq6, d_x, d_y_q6_b1, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(mq6, d_x, d_y_q6, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mfp8, d_x, d_y_fp8, B, nullptr, err), err.c_str());

        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_q6_batch(mq6, d_x, d_y_gemm, B, d_w_scr, d_x_scr, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        blas.release();

        std::vector<float> hy_q6(B * R), hy_b1(R), hy_fp8(B * R), hy_gemm(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_q6.data(), d_y_q6, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_b1.data(), d_y_q6_b1, R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_fp8.data(), d_y_fp8, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_gemm.data(), d_y_gemm, B * R * 4, err), err.c_str());

        double q6_err2 = 0.0, fp8_err2 = 0.0, ref2 = 0.0, gemm_err2 = 0.0, b1_diff = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float ref = 0.0f;
                for (uint32_t c = 0; c < C; ++c) ref += h_w[r * C + c] * h_x[b * C + c];
                const double eq6 = hy_q6[b * R + r] - ref;
                const double efp8 = hy_fp8[b * R + r] - ref;
                const double egm = hy_gemm[b * R + r] - hy_q6[b * R + r];
                q6_err2 += eq6 * eq6;
                fp8_err2 += efp8 * efp8;
                gemm_err2 += egm * egm;
                ref2 += static_cast<double>(ref) * ref;
                if (b == 0) b1_diff = std::max(b1_diff, static_cast<double>(std::fabs(hy_b1[r] - hy_q6[r])));
            }
        }
        const double q6_rel = std::sqrt(q6_err2 / ref2);
        const double fp8_rel = std::sqrt(fp8_err2 / ref2);
        const double gemm_rel = std::sqrt(gemm_err2 / ref2);
        std::printf("[PASS] Q6_32 TC vs BF16 & FP8 (B=%u, q6_rel=%.5f vs fp8_rel=%.5f, b1_diff=%.2e, gemm_rel=%.5f)\n",
                    B, q6_rel, fp8_rel, b1_diff, gemm_rel);
        EXTENSA_ASSERT(q6_rel < fp8_rel && q6_rel < 0.015 && b1_diff < 5e-2 && gemm_rel < 5e-3);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase8_elastic_paged_kv() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;
    std::string err;
    // Verify bit-exact parity between flat QSA KV+indexer and 3-page hybrid VRAM + GPU-mapped pinned host RAM
    // across 2,060 tokens (crossing both 1,024-token page boundaries and the 2,048 sparse indexer budget!).
    constexpr uint32_t kTotalToks = 2060u;
    constexpr uint32_t kPages = 3u;
    constexpr uint32_t kLayerIdx = 3u;
    constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
    constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
    constexpr int32_t budget = 2048;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());

    // 2 VRAM pages (pages 0 & 2) + 1 GPU-mapped pinned host RAM page (page 1)!
    auto* d_pg0 = static_cast<uint8_t*>(arena.alloc(KV::kPageBytes, 256));
    auto* d_pg2 = static_cast<uint8_t*>(arena.alloc(KV::kPageBytes, 256));
    void* h_pg1 = nullptr;
    void* d_pg1_void = nullptr;
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pg1, d_pg1_void, KV::kPageBytes, err), err.c_str());
    auto* d_pg1 = static_cast<uint8_t*>(d_pg1_void);
    uint8_t* h_ptrs[kPages] = {d_pg0, d_pg1, d_pg2};
    auto** d_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs, h_ptrs, sizeof(h_ptrs), err), err.c_str());
    KV kv{d_ptrs, kLayerIdx};

    // Legacy flat buffers for exact reference
    const uint32_t max_blk = kTotalToks / 4u + 4u;
    auto* d_fk = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * head_dim, 256));
    auto* d_fks = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * 4u * 2u, 256));
    auto* d_fv = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * head_dim, 256));
    auto* d_fvs = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * 4u * 2u, 256));
    auto* d_fpk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(max_blk) * idx_d * 4u, 256));

    auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4u, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4u, 256));
    auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4u, 256));
    auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4u, 256));
    auto* d_tail_f = static_cast<float*>(arena.alloc(3u * idx_d * 4u, 256));
    auto* d_tail_p = static_cast<float*>(arena.alloc(3u * idx_d * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_f, 3u * idx_d * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_p, 3u * idx_d * 4u, err), err.c_str());

    std::vector<float> ones_h(head_dim, 1.0f), ones_i(idx_d, 1.0f);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, ones_h.data(), head_dim * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, ones_h.data(), head_dim * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, ones_i.data(), idx_d * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, ones_i.data(), idx_d * 4u, err), err.c_str());

    constexpr uint32_t kChunk = 256u;
    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4u, 256));
    auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
    auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4u, 256));
    auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4u, 256));
    auto* d_out_f = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4u, 256));
    auto* d_out_p = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4u, 256));
    const uint32_t s_stride = max_blk + 16u;
    auto* d_sc = static_cast<float*>(arena.alloc(8ull * s_stride * 4u, 256));
    auto* d_cells_f = static_cast<int32_t*>(arena.alloc(8ull * budget * 4u, 256));
    auto* d_cells_p = static_cast<int32_t*>(arena.alloc(8ull * budget * 4u, 256));

    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_qf(kChunk * h_q * 2u * head_dim), h_ki(kChunk * h_kv * head_dim),
        h_vi(kChunk * h_kv * head_dim), h_iqk(kChunk * idx_proj);

    for (uint32_t pos = 0; pos < kTotalToks; pos += kChunk) {
        const uint32_t tc = std::min<uint32_t>(kChunk, kTotalToks - pos);
        for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = dist(rng);
        for (size_t i = 0; i < tc * h_kv * head_dim; ++i) { h_ki[i] = dist(rng); h_vi[i] = dist(rng); }
        for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = dist(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), tc * h_kv * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), tc * h_kv * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), tc * idx_proj * 4u, err), err.c_str());

        // Populate flat reference
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
            d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, d_fk, d_fks, d_fv, d_fvs,
            static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
            d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_f, d_fpk,
            static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err), err.c_str());

        // Populate paged (VRAM pg0 + Host-Mapped pg1 + VRAM pg2!)
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
            d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
            static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
            d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_p, nullptr,
            static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv), err.c_str());

        if (pos + tc == kTotalToks) {
            // Run 6-token sparse verify window right past 2,048 (positions 2054..2059)!
            constexpr uint32_t W = 6u;
            const uint32_t base_off = tc - W;
            const int32_t base_p = static_cast<int32_t>(kTotalToks - W);
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_iqk + base_off * idx_proj, idx_proj, d_iqn, d_fpk, d_sc, s_stride, d_cells_f,
                base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, d_fk, d_fks, d_fv, d_fvs,
                d_qf + base_off * h_q * 2u * head_dim, d_out_f, base_p, W, h_q, h_kv, head_dim,
                nullptr, err, d_cells_f, budget), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_iqk + base_off * idx_proj, idx_proj, d_iqn, nullptr, d_sc, s_stride, d_cells_p,
                base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + base_off * h_q * 2u * head_dim, d_out_p, base_p, W, h_q, h_kv, head_dim,
                nullptr, err, d_cells_p, budget, kv), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> hf(W * h_q * head_dim), hp(W * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hf.data(), d_out_f, hf.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hp.data(), d_out_p, hp.size() * 4u, err), err.c_str());
            float max_diff = 0.0f;
            for (size_t i = 0; i < hf.size(); ++i) max_diff = std::max(max_diff, std::fabs(hf[i] - hp[i]));
            std::printf("[PASS] phase8_elastic_paged_kv (2060 tok, VRAM+MappedHost, sparse W=6, max_diff=%.2e)\n", max_diff);
            EXTENSA_ASSERT(max_diff == 0.0f);
        }
    }
    cuda_free_pinned_small(h_pg1);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase9_draft_gather_and_gpu_selector() {
    using namespace extensa;
    std::string err;

    // 1. Test gemv_q6_gather_batch exact parity vs gemv_q6_batch + dynamic topk_logprobs supplement!
    constexpr uint32_t R = 256u;
    constexpr uint32_t C = 2048u;
    constexpr uint32_t B = 7u;
    constexpr uint32_t kMaxSupp = 128u;
    constexpr uint32_t kActiveSupp = 37u;
    constexpr uint32_t kBaseRows = 128u;
    constexpr uint32_t kTopK = 16u;

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(R) * C);
    for (auto& v : h_w_bf16) v = f32_to_bf16(wdist(rng));
    std::vector<float> h_x(static_cast<size_t>(B) * C);
    for (auto& v : h_x) v = wdist(rng);

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(h_w_bf16.size() * 2u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2u, err), err.c_str());

    ops::Q6Matrix q6;
    q6.rows = R;
    q6.cols = C;
    q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
    q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());

    auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4u, 256));
    auto* d_y_full = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * R * 4u, 256));
    auto* d_y_gather = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kMaxSupp * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4u, err), err.c_str());

    std::vector<int32_t> h_supp_ids(kActiveSupp);
    for (uint32_t i = 0; i < kActiveSupp; ++i) h_supp_ids[i] = static_cast<int32_t>(kBaseRows + (i * 3u) % (R - kBaseRows));
    // Ensure uniqueness for topk_logprobs test
    std::sort(h_supp_ids.begin(), h_supp_ids.end());
    h_supp_ids.erase(std::unique(h_supp_ids.begin(), h_supp_ids.end()), h_supp_ids.end());
    const uint32_t n_supp = static_cast<uint32_t>(h_supp_ids.size());

    auto* d_supp_ids = static_cast<int32_t*>(arena.alloc(kMaxSupp * 4u, 256));
    auto* d_supp_cnt = static_cast<uint32_t*>(arena.alloc(256u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_ids, h_supp_ids.data(), n_supp * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_cnt, &n_supp, sizeof(uint32_t), err), err.c_str());

    EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6, d_x, d_y_full, B, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::gemv_q6_gather_batch(q6, d_supp_ids, d_supp_cnt, kMaxSupp, d_x, d_y_gather, B, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_y_full(static_cast<size_t>(B) * R);
    std::vector<float> h_y_gather(static_cast<size_t>(B) * kMaxSupp);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_full.data(), d_y_full, h_y_full.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_gather.data(), d_y_gather, h_y_gather.size() * 4u, err), err.c_str());

    float gather_max_diff = 0.0f;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < n_supp; ++i) {
            const float ref = h_y_full[static_cast<size_t>(b) * R + static_cast<uint32_t>(h_supp_ids[i])];
            const float got = h_y_gather[static_cast<size_t>(b) * kMaxSupp + i];
            gather_max_diff = std::max(gather_max_diff, std::fabs(ref - got));
        }
    }
    std::printf("[PASS] phase9_gemv_q6_gather_batch (B=%u, n_supp=%u, max_diff=%.2e)\n", B, n_supp, gather_max_diff);
    EXTENSA_ASSERT(gather_max_diff == 0.0f);

    // 2. Test dynamic topk_logprobs with gather supplement + empty-supplement guard!
    ops::Q6Matrix q6_lo = q6;
    q6_lo.rows = kBaseRows;
    auto* d_y_lo = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kBaseRows * 4u, 256));
    EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6_lo, d_x, d_y_lo, B, nullptr, err), err.c_str());
    auto* d_scratch = static_cast<float*>(arena.alloc(
        models::qwen4_moe::dflash2_kernels::topk_logprobs_scratch_floats(B, R, kTopK) * 4u, 256));
    auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(B) * kTopK * 4u, 256));
    auto* d_lp = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kTopK * 4u, 256));
    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::topk_logprobs(
                           d_y_lo, B, kBaseRows, kTopK, d_scratch, d_ids, d_lp, nullptr, err,
                           d_y_gather, 0u, kMaxSupp, d_supp_ids, d_supp_cnt, R),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_ids(static_cast<size_t>(B) * kTopK);
    std::vector<float> h_lp(static_cast<size_t>(B) * kTopK);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids.data(), d_ids, h_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_lp.data(), d_lp, h_lp.size() * 4u, err), err.c_str());

    float topk_lp_diff = 0.0f;
    for (uint32_t b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> ref_cands;
        for (uint32_t i = 0; i < kBaseRows; ++i)
            ref_cands.emplace_back(h_y_full[static_cast<size_t>(b) * R + i], static_cast<int32_t>(i));
        for (uint32_t i = 0; i < n_supp; ++i)
            ref_cands.emplace_back(h_y_full[static_cast<size_t>(b) * R + static_cast<uint32_t>(h_supp_ids[i])], h_supp_ids[i]);
        float mx = -1e30f;
        for (const auto& p : ref_cands) mx = std::max(mx, p.first);
        double sum = 0.0;
        for (const auto& p : ref_cands) sum += std::exp(static_cast<double>(p.first - mx));
        const float lse = mx + static_cast<float>(std::log(sum));
        std::sort(ref_cands.begin(), ref_cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (uint32_t k = 0; k < kTopK; ++k) {
            EXTENSA_ASSERT(h_ids[static_cast<size_t>(b) * kTopK + k] == ref_cands[k].second);
            topk_lp_diff = std::max(topk_lp_diff, std::fabs(h_lp[static_cast<size_t>(b) * kTopK + k] - (ref_cands[k].first - lse)));
        }
    }
    // Also verify n_supp == 0 does not produce NaN!
    const uint32_t zero_supp = 0u;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_cnt, &zero_supp, sizeof(uint32_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::topk_logprobs(
                           d_y_lo, B, kBaseRows, kTopK, d_scratch, d_ids, d_lp, nullptr, err,
                           d_y_gather, 0u, kMaxSupp, d_supp_ids, d_supp_cnt, R),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> h_lp_zero(static_cast<size_t>(B) * kTopK);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_lp_zero.data(), d_lp, h_lp_zero.size() * 4u, err), err.c_str());
    for (float v : h_lp_zero) EXTENSA_ASSERT(std::isfinite(v));
    std::printf("[PASS] phase9_topk_dynamic_supplement (exact IDs, lp_diff=%.2e, empty-supp finite)\n", topk_lp_diff);
    EXTENSA_ASSERT(topk_lp_diff < 1e-5f);

    // 3. Test GPU lazy rank-256 candidate selector (GPU-mapped pinned host codebooks) vs CPU reference!
    constexpr uint32_t kSelVocab = 1024u;
    constexpr uint32_t kRank = 256u;
    void* h_pred_p = nullptr;
    void* d_pred_p = nullptr;
    void* h_succ_p = nullptr;
    void* d_succ_p = nullptr;
    const uint64_t cb_bytes = static_cast<uint64_t>(kSelVocab) * kRank * sizeof(uint16_t);
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pred_p, d_pred_p, cb_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_succ_p, d_succ_p, cb_bytes, err), err.c_str());
    auto* hp = static_cast<uint16_t*>(h_pred_p);
    auto* hs = static_cast<uint16_t*>(h_succ_p);
    for (uint64_t i = 0; i < static_cast<uint64_t>(kSelVocab) * kRank; ++i) {
        hp[i] = f32_to_bf16(wdist(rng));
        hs[i] = f32_to_bf16(wdist(rng));
    }

    std::vector<int32_t> h_cids(B * kTopK);
    std::vector<float> h_clp(B * kTopK);
    std::vector<float> h_selh(B * kRank);
    std::uniform_int_distribution<int32_t> idist(0, static_cast<int32_t>(kSelVocab - 1u));
    std::uniform_real_distribution<float> lpdist(-4.0f, -0.05f);
    for (auto& x : h_cids) x = idist(rng);
    for (auto& x : h_clp) x = lpdist(rng);
    for (auto& x : h_selh) x = wdist(rng);
    const int32_t anchor = 137;

    int32_t cpu_out[B]{};
    float cpu_probs[B]{};
    models::qwen4_moe::dflash2_select_candidate_path_cpu(
        h_cids.data(), h_clp.data(), h_selh.data(), hp, hs, anchor, B, kTopK, kRank, cpu_out, cpu_probs);

    auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
    auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
    auto* d_selh = static_cast<float*>(arena.alloc(h_selh.size() * 4u, 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(256u, 256));
    auto* d_out_tok = static_cast<int32_t*>(arena.alloc(256u, 256));
    auto* d_out_prob = static_cast<float*>(arena.alloc(256u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_selh, h_selh.data(), h_selh.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &anchor, sizeof(int32_t), err), err.c_str());

    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::lazy_select_candidate_path(
                           d_cids, d_clp, d_selh,
                           static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                           d_anchor, B, kTopK, kRank, kSelVocab, d_out_tok, d_out_prob, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    int32_t gpu_out[B]{};
    float gpu_probs[B]{};
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_out, d_out_tok, sizeof(gpu_out), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_probs, d_out_prob, sizeof(gpu_probs), err), err.c_str());

    float prob_diff = 0.0f;
    for (uint32_t p = 0; p < B; ++p) {
        EXTENSA_ASSERT(gpu_out[p] == cpu_out[p]);
        prob_diff = std::max(prob_diff, std::fabs(gpu_probs[p] - cpu_probs[p]));
    }
    std::printf("[PASS] phase9_gpu_lazy_selector (7/7 exact token IDs, prob_diff=%.2e)\n", prob_diff);
    EXTENSA_ASSERT(prob_diff < 1e-5f);

    cuda_free_pinned_small(h_pred_p);
    cuda_free_pinned_small(h_succ_p);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase9b_microkernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Verify multi-CTA argmax_batch_f32 + topk_batch_f32 (top_k=40 & 64) on full 8 x 248,320 logits with ties!
    constexpr uint32_t B = 8u;
    constexpr uint32_t V = 248320u;
    std::mt19937 rng(9002);
    std::uniform_real_distribution<float> ldist(-12.0f, 12.0f);
    std::vector<float> h_logits(static_cast<size_t>(B) * V);
    for (auto& x : h_logits) x = ldist(rng);
    // Inject exact ties, -0.0f, and high values at boundary indices!
    for (uint32_t b = 0; b < B; ++b) {
        h_logits[static_cast<size_t>(b) * V + 17] = 15.25f;
        h_logits[static_cast<size_t>(b) * V + 99999] = 15.25f;  // lower ID (17) must win!
        h_logits[static_cast<size_t>(b) * V + (V - 1u)] = 14.5f;
        h_logits[static_cast<size_t>(b) * V + 4096] = -0.0f;
    }

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * 4u, 256));
    auto* d_scratch = arena.alloc(static_cast<uint64_t>(B) * 64u * 64u * 8u, 256);
    auto* d_arg_ids = static_cast<int32_t*>(arena.alloc(B * 4u, 256));
    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(B) * 64u * 4u, 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * 64u * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4u, err), err.c_str());

    EXTENSA_ASSERT_MSG(kernels::argmax_batch_f32(d_logits, B, V, d_scratch, d_arg_ids, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::topk_batch_f32(d_logits, B, V, 64u, d_scratch, d_tk_ids, d_tk_vals, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_arg(B);
    std::vector<int32_t> h_tk_ids(static_cast<size_t>(B) * 64u);
    std::vector<float> h_tk_vals(static_cast<size_t>(B) * 64u);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_arg.data(), d_arg_ids, h_arg.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tk_ids.data(), d_tk_ids, h_tk_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tk_vals.data(), d_tk_vals, h_tk_vals.size() * 4u, err), err.c_str());

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> ref(V);
        const float* lr = h_logits.data() + static_cast<size_t>(b) * V;
        for (uint32_t i = 0; i < V; ++i) ref[i] = {lr[i], static_cast<int32_t>(i)};
        std::partial_sort(ref.begin(), ref.begin() + 64, ref.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        EXTENSA_ASSERT(h_arg[b] == ref[0].second);
        EXTENSA_ASSERT(h_arg[b] == 17);
        for (uint32_t k = 0; k < 64u; ++k) {
            EXTENSA_ASSERT(h_tk_ids[static_cast<size_t>(b) * 64u + k] == ref[k].second);
            EXTENSA_ASSERT(h_tk_vals[static_cast<size_t>(b) * 64u + k] == ref[k].first);
        }
    }
    std::printf("[PASS] phase9b_argmax_and_topk64_batch (8 x 248320, exact ties & bit-exact top-64)\n");

    // 2. Verify GQA group-4 shared verify attention vs single-head reference kernel (exact causal parity!)
    constexpr uint32_t kSeq = 135u;  // non-multiple of 4 to test tail!
    constexpr uint32_t kW = 6u;
    constexpr uint32_t kHq = 16u, kHkv = 2u, kHd = 256u;
    auto* d_k = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * kHd, 256));
    auto* d_ks = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * 4u * 2u, 256));
    auto* d_v = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * kHd, 256));
    auto* d_vs = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * 4u * 2u, 256));
    auto* d_q = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));
    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * 2u * kHd * 4u, 256));
    auto* d_out_grp4 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));
    auto* d_out_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));

    std::uniform_int_distribution<int> i8dist(-120, 120);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<int8_t> hk(static_cast<size_t>(kSeq) * kHkv * kHd), hv(static_cast<size_t>(kSeq) * kHkv * kHd);
    std::vector<uint16_t> hks(static_cast<size_t>(kSeq) * kHkv * 4u, 0x2C00u), hvs(static_cast<size_t>(kSeq) * kHkv * 4u, 0x2C00u);  // FP16 0.0625
    std::vector<float> hq(static_cast<size_t>(kW) * kHq * kHd), hqf(static_cast<size_t>(kW) * kHq * 2u * kHd);
    for (auto& x : hk) x = static_cast<int8_t>(i8dist(rng));
    for (auto& x : hv) x = static_cast<int8_t>(i8dist(rng));
    for (auto& x : hq) x = fdist(rng);
    for (auto& x : hqf) x = fdist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, hk.data(), hk.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, hv.data(), hv.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ks, hks.data(), hks.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vs, hvs.data(), hvs.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, hq.data(), hq.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, hqf.data(), hqf.size() * 4u, err), err.c_str());

    const int32_t base_pos = static_cast<int32_t>(kSeq - kW);
    EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                           d_q, d_k, d_ks, d_v, d_vs, d_qf, d_out_grp4, base_pos, kW, kHq, kHkv, kHd, nullptr, err),
                       err.c_str());
    for (uint32_t s = 0; s < kW; ++s) {
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               d_q + static_cast<size_t>(s) * kHq * kHd, d_k, d_ks, d_v, d_vs,
                               d_qf + static_cast<size_t>(s) * kHq * 2u * kHd, nullptr,
                               d_out_ref + static_cast<size_t>(s) * kHq * kHd,
                               base_pos + static_cast<int32_t>(s) + 1, kHq, kHkv, kHd, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> ho_g4(static_cast<size_t>(kW) * kHq * kHd), ho_ref(static_cast<size_t>(kW) * kHq * kHd);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ho_g4.data(), d_out_grp4, ho_g4.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ho_ref.data(), d_out_ref, ho_ref.size() * 4u, err), err.c_str());
    float g4_diff = 0.0f;
    for (size_t i = 0; i < ho_g4.size(); ++i) g4_diff = std::max(g4_diff, std::fabs(ho_g4[i] - ho_ref[i]));
    std::printf("[PASS] phase9b_qsa_gqa_window_parity (seq=%u, W=%u, max_diff=%.2e)\n", kSeq, kW, g4_diff);
    EXTENSA_ASSERT(g4_diff < 1e-5f);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase10_indexer_128k() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // Test SPEC-05 A0 multi-CTA tiled score + 4-pass radix compact at 128K (32,768 blocks) with forced equal-score ties!
    constexpr uint32_t kSeq = 131075u;  // 32,768 pooled blocks + 3 tail cells!
    constexpr uint32_t kBlocks = kSeq >> 2;
    constexpr uint32_t kBudget = 2048u;
    constexpr uint32_t kW = 8u;
    constexpr uint32_t kIdxH = 4u, kIdxD = 128u, kIdxProj = 640u, kNRot = 64u;
    constexpr uint32_t kStride = kBlocks + 16u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto* d_pk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kBlocks) * kIdxD * 4u, 256));
    auto* d_qln = static_cast<float*>(arena.alloc(kIdxD * 4u, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kIdxProj * 4u, 256));
    auto* d_sc_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kStride * 4u, 256));
    auto* d_sc_ref = static_cast<float*>(arena.alloc((kBlocks + 1024ull) * 4u, 256));
    auto* d_cells_win = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kW) * kBudget * 4u, 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(kBudget * 4u, 256));

    std::mt19937 rng(10128);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_pk(static_cast<size_t>(kBlocks) * kIdxD);
    for (auto& x : h_pk) x = dist(rng);
    // Force 100 identical blocks to stress exact tie-breaking at the radix threshold!
    for (uint32_t b = 1000u; b < 1100u; ++b) {
        std::memcpy(h_pk.data() + static_cast<size_t>(b) * kIdxD, h_pk.data(), kIdxD * sizeof(float));
    }
    std::vector<float> h_qln(kIdxD, 1.0f);
    std::vector<float> h_iqk(static_cast<size_t>(kW) * kIdxProj);
    for (auto& x : h_iqk) x = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pk, h_pk.data(), h_pk.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4u, err), err.c_str());

    const int32_t base_pos = static_cast<int32_t>(kSeq - kW);
    // Warmup + timed 128K 8-token sparse select
    EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                           d_iqk, kIdxProj, d_qln, d_pk, d_sc_win, kStride, d_cells_win,
                           base_pos, kW, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) {
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk, kIdxProj, d_qln, d_pk, d_sc_win, kStride, d_cells_win,
                               base_pos, kW, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    const double ms_per_layer = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

    // Bit-exact check on last verify row (pos = 131074, 32768 blocks + 3 tail) vs reference qsa_indexer_select!
    const int32_t last_pos = base_pos + static_cast<int32_t>(kW - 1u);
    EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(
                           d_iqk + static_cast<size_t>(kW - 1u) * kIdxProj, d_qln, d_pk, d_sc_ref, d_cells_ref,
                           last_pos, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_cw(kBudget), h_cr(kBudget);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cw.data(), d_cells_win + static_cast<size_t>(kW - 1u) * kBudget, kBudget * 4u, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cr.data(), d_cells_ref, kBudget * 4u, err), err.c_str());
    const uint32_t n_expected = (((kBudget - (kSeq & 3u)) & ~3u) + (kSeq & 3u));
    for (uint32_t i = 0; i < n_expected; ++i) {
        EXTENSA_ASSERT_MSG(h_cw[i] == h_cr[i], "128K indexer_select_window cell mismatch vs reference");
    }
    std::printf("[PASS] phase10_indexer_128k (32768 blks, W=8, %u/%u exact cells, %.3f ms/layer -> %.2f ms/10L)\n",
                n_expected, n_expected, ms_per_layer, ms_per_layer * 10.0);

    // 2. Verify batched PLE gate_broadcast + dilated_conv_residual_window vs per-token reference (exact parity!)
    constexpr uint32_t kPleB = 24u, kPleH = 2048u, kPleHc = 4u, kPleDim = kPleH * kPleHc;
    auto* d_k = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_q = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_v = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleH * 4u, 256));
    auto* d_cw = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 4u * 4u, 256));
    auto* d_g_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_g_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_R_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_R_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_h_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 9u * 4u, 256));
    auto* d_h_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 9u * 4u, 256));

    std::vector<float> h_k(kPleB * kPleDim), h_q(kPleB * kPleDim), h_v(kPleB * kPleH), h_convw(kPleDim * 4u);
    std::vector<float> h_R(kPleB * kPleDim), h_hist(kPleDim * 9u);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    for (auto& x : h_convw) x = dist(rng);
    for (auto& x : h_R) x = dist(rng);
    for (auto& x : h_hist) x = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_convw.data(), h_convw.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_win, h_R.data(), h_R.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist.data(), h_hist.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_win, h_hist.data(), h_hist.size() * 4u, err), err.c_str());

    for (uint32_t t = 0u; t < kPleB; ++t) {
        EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_k + t * kPleDim, d_q + t * kPleDim, d_v + t * kPleH,
                                                       d_g_ref + t * kPleDim, kPleH, kPleHc, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual(d_h_ref, d_g_ref + t * kPleDim, d_cw,
                                                              d_g_ref + t * kPleDim, d_R_ref + t * kPleDim,
                                                              kPleDim, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_k, d_q, d_v, d_g_win, kPleH, kPleHc, nullptr, err, kPleB), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_win, d_g_win, d_cw, d_g_win, d_R_win, kPleDim, kPleB, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> o_ref(kPleB * kPleDim), o_win(kPleB * kPleDim), hr_out(kPleDim * 9u), hw_out(kPleDim * 9u);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_R_ref, o_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_win.data(), d_R_win, o_win.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr_out.data(), d_h_ref, hr_out.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hw_out.data(), d_h_win, hw_out.size() * 4u, err), err.c_str());
    float ple_diff = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) ple_diff = std::max(ple_diff, std::fabs(o_ref[i] - o_win[i]));
    for (size_t i = 0; i < hr_out.size(); ++i) ple_diff = std::max(ple_diff, std::fabs(hr_out[i] - hw_out[i]));
    std::printf("[PASS] phase10_ple_batched_window (B=%u, 9-slot halo, max_diff=%.2e)\n", kPleB, ple_diff);
    EXTENSA_ASSERT(ple_diff == 0.0f);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase11_gpu_rep_penalty_philox_and_verify_ple() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. Stateless Philox4x32-10 determinism, range [0, 1), and seed/pos/purpose sensitivity
    double mean = 0.0;
    for (uint32_t pos = 0u; pos < 10000u; ++pos) {
        const float u = extensa::ops::philox_u01(1337ull, pos, extensa::ops::kPhiloxAccept);
        EXTENSA_ASSERT(u >= 0.0f && u < 1.0f);
        EXTENSA_ASSERT(u == extensa::ops::philox_u01(1337ull, pos, extensa::ops::kPhiloxAccept));
        mean += static_cast<double>(u);
    }
    mean /= 10000.0;
    EXTENSA_ASSERT(mean > 0.48 && mean < 0.52);
    EXTENSA_ASSERT(extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxAccept) !=
                   extensa::ops::philox_u01(43ull, 7u, extensa::ops::kPhiloxAccept));
    EXTENSA_ASSERT(extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxAccept) !=
                   extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxCorrect));
    std::printf("[PASS] phase11_philox4x32_10 (10k draws, mean=%.4f, deterministic)\n", mean);

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    std::mt19937 rng(202611);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // 2. On-GPU repetition penalty across V=8 verify rows (duplicates in recent + repeated unseen draft tokens!)
    constexpr uint32_t kV = 8u, kVocab = 1024u;
    constexpr float kRp = 1.15f;
    std::vector<float> h_logits(kV * kVocab);
    for (auto& x : h_logits) x = dist(rng);
    std::vector<int32_t> recent = {5, 17, 5, 5, 42, 900, 17, 1023, 0, 42};
    std::vector<int32_t> drafts = {5, 77, 77, 17, 300, 77, 5};  // 77 & 300 not in recent!

    // Reference sequential host penalty
    std::vector<float> ref_logits = h_logits;
    std::vector<int32_t> cur_rec = recent;
    for (uint32_t r = 0u; r < kV; ++r) {
        float* lr = ref_logits.data() + static_cast<size_t>(r) * kVocab;
        for (int32_t t : cur_rec) {
            lr[t] = (lr[t] > 0.0f) ? (lr[t] / kRp) : (lr[t] * kRp);
        }
        if (r < drafts.size()) cur_rec.push_back(drafts[r]);
    }

    // Pack unique (pen_ids, pen_counts) + unseen drafts
    std::vector<int32_t> srec = recent;
    std::sort(srec.begin(), srec.end());
    std::vector<int32_t> pen_ids;
    std::vector<uint32_t> pen_counts;
    for (size_t i = 0; i < srec.size();) {
        int32_t tok = srec[i];
        uint32_t cnt = 1u;
        while (i + cnt < srec.size() && srec[i + cnt] == tok) ++cnt;
        pen_ids.push_back(tok);
        pen_counts.push_back(cnt);
        i += cnt;
    }
    const size_t base_u = pen_ids.size();
    for (int32_t d : drafts) {
        if (std::binary_search(pen_ids.begin(), pen_ids.begin() + static_cast<std::ptrdiff_t>(base_u), d)) continue;
        if (std::find(pen_ids.begin() + static_cast<std::ptrdiff_t>(base_u), pen_ids.end(), d) == pen_ids.end()) {
            pen_ids.push_back(d);
            pen_counts.push_back(0u);
        }
    }

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * 4u, 256));
    auto* d_pids = static_cast<int32_t*>(arena.alloc(pen_ids.size() * 4u, 256));
    auto* d_pcnt = static_cast<uint32_t*>(arena.alloc(pen_counts.size() * 4u, 256));
    auto* d_drafts = static_cast<int32_t*>(arena.alloc(drafts.size() * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pids, pen_ids.data(), pen_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pcnt, pen_counts.data(), pen_counts.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_drafts, drafts.data(), drafts.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::apply_repetition_penalty_batch(
                           d_logits, kV, kVocab, d_pids, d_pcnt, static_cast<uint32_t>(pen_ids.size()),
                           d_drafts, static_cast<uint32_t>(drafts.size()), kRp, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> got_logits(h_logits.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_logits.data(), d_logits, got_logits.size() * 4u, err), err.c_str());
    float rp_diff = 0.0f;
    for (size_t i = 0; i < got_logits.size(); ++i) rp_diff = std::max(rp_diff, std::fabs(got_logits[i] - ref_logits[i]));
    std::printf("[PASS] phase11_gpu_rep_penalty_batch (V=%u, max_diff=%.2e)\n", kV, rp_diff);
    EXTENSA_ASSERT(rp_diff == 0.0f);

    // 3. Batched replicate_embed_bf16_to_hc(batch=8)
    constexpr uint32_t kH = 2048u, kHc = 4u, kDim = kH * kHc;
    std::vector<uint16_t> h_emb(kV * kH);
    for (auto& b : h_emb) b = f32_to_bf16(dist(rng));
    auto* d_emb = static_cast<uint16_t*>(arena.alloc(h_emb.size() * 2u, 256));
    auto* d_R_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_R_bat = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb, h_emb.data(), h_emb.size() * 2u, err), err.c_str());
    for (uint32_t t = 0u; t < kV; ++t) {
        EXTENSA_ASSERT_MSG(kernels::replicate_embed_bf16_to_hc(d_emb + t * kH, d_R_ref + t * kDim, kH, kHc, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(kernels::replicate_embed_bf16_to_hc(d_emb, d_R_bat, kH, kHc, nullptr, err, kV), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> r_ref(kV * kDim), r_bat(kV * kDim);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_bat.data(), d_R_bat, r_bat.size() * 4u, err), err.c_str());
    float emb_diff = 0.0f;
    for (size_t i = 0; i < r_ref.size(); ++i) emb_diff = std::max(emb_diff, std::fabs(r_ref[i] - r_bat[i]));
    std::printf("[PASS] phase11_replicate_embed_batch (V=%u, max_diff=%.2e)\n", kV, emb_diff);
    EXTENSA_ASSERT(emb_diff == 0.0f);

    // 4. Batched verify PLE dilated conv with inline small snapshots (t=0..V-2)
    constexpr uint64_t kPleHistBytes = static_cast<uint64_t>(kDim) * 9u * sizeof(float);
    constexpr uint64_t kSnapOff = 512ull;
    constexpr uint64_t kSnapStride = ((kSnapOff + kPleHistBytes) + 255ull) & ~255ull;
    auto* d_norm = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_gated = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_cw = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kDim) * 4u * 4u, 256));
    auto* d_h_ref = static_cast<float*>(arena.alloc(kPleHistBytes, 256));
    auto* d_h_win = static_cast<float*>(arena.alloc(kPleHistBytes, 256));
    auto* d_snaps = static_cast<uint8_t*>(arena.alloc(kSnapStride * (kV - 1u), 256));
    std::vector<float> h_norm(kV * kDim), h_gated(kV * kDim), h_cw(kDim * 4u), h_hist(kDim * 9u);
    for (auto& x : h_norm) x = dist(rng);
    for (auto& x : h_gated) x = dist(rng);
    for (auto& x : h_cw) x = dist(rng);
    for (auto& x : h_hist) x = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gated, h_gated.data(), h_gated.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist.data(), kPleHistBytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_win, h_hist.data(), kPleHistBytes, err), err.c_str());

    std::vector<std::vector<float>> ref_snaps(kV - 1u, std::vector<float>(kDim * 9u));
    for (uint32_t t = 0u; t < kV; ++t) {
        EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual(d_h_ref, d_norm + t * kDim, d_cw,
                                                              d_gated + t * kDim, d_R_ref + t * kDim,
                                                              kDim, nullptr, err),
                           err.c_str());
        if (t + 1u < kV) {
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_snaps[t].data(), d_h_ref, kPleHistBytes, err), err.c_str());
        }
    }
    EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_win, d_norm, d_cw, d_gated, d_R_bat,
                                                                 kDim, kV, nullptr, err,
                                                                 d_snaps, kSnapStride, kSnapOff),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    float snap_diff = 0.0f;
    std::vector<float> got_snap(kDim * 9u);
    for (uint32_t t = 0u; t + 1u < kV; ++t) {
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_snap.data(), d_snaps + t * kSnapStride + kSnapOff, kPleHistBytes, err), err.c_str());
        for (size_t i = 0; i < got_snap.size(); ++i) {
            snap_diff = std::max(snap_diff, std::fabs(got_snap[i] - ref_snaps[t][i]));
        }
    }
    std::printf("[PASS] phase11_ple_verify_inline_snapshots (V=%u, %u snaps, max_diff=%.2e)\n", kV, kV - 1u, snap_diff);
    EXTENSA_ASSERT(snap_diff == 0.0f);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage2_stochastic_gpu_and_block_verify() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    // 1. Philox4x32-10 Host vs Device bit-exact parity across 10,000 tuples
    {
        constexpr uint32_t kN = 10000u;
        const uint64_t seed = 0x123456789ABCDEF0ull;
        std::vector<uint32_t> h_pos(kN), h_purp(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_pos[i] = i * 7u + 3u;
            h_purp[i] = i % 8u;
        }
        auto* d_pos = static_cast<uint32_t*>(arena.alloc(kN * sizeof(uint32_t), 256));
        auto* d_purp = static_cast<uint32_t*>(arena.alloc(kN * sizeof(uint32_t), 256));
        auto* d_u01 = static_cast<float*>(arena.alloc(kN * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, h_pos.data(), kN * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_purp, h_purp.data(), kN * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::test_philox_u01_gpu(seed, d_pos, d_purp, kN, d_u01, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_u01(kN);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_u01.data(), d_u01, kN * sizeof(float), err), err.c_str());
        for (uint32_t i = 0; i < kN; ++i) {
            const float ref = ops::philox_u01(seed, h_pos[i], h_purp[i]);
            EXTENSA_ASSERT(h_u01[i] == ref);
        }
        std::printf("[PASS] stage2_philox_host_device_parity (%u tuples, 0 ULP diff)\n", kN);
    }

    // 2. Duplicate supplement ID guard + out_lse parity in topk_logprobs
    {
        constexpr uint32_t kRows = 2u, kVocab = 256u, kTotalVocab = 512u, kSupp = 8u, kTopK = 16u;
        std::vector<float> h_lo(kRows * kVocab, -2.0f);
        h_lo[0 * kVocab + 10] = 5.0f;
        h_lo[0 * kVocab + 20] = 4.0f;
        h_lo[1 * kVocab + 5] = 6.0f;
        std::vector<int32_t> h_sp_ids = {10, 20, 300, 301, 5, 400, 512, -1};  // 10,20,5 overlap vocab; 512,-1 OOB!
        std::vector<float> h_sp_logits(kRows * kSupp, -1.0f);
        h_sp_logits[0 * kSupp + 0] = 5.0f;   // duplicate of id=10!
        h_sp_logits[0 * kSupp + 2] = 4.5f;   // valid supplement id=300
        h_sp_logits[1 * kSupp + 4] = 6.0f;   // duplicate of id=5!
        h_sp_logits[1 * kSupp + 5] = 5.5f;   // valid supplement id=400

        auto* d_lo = static_cast<float*>(arena.alloc(h_lo.size() * 4u, 256));
        auto* d_sp = static_cast<float*>(arena.alloc(h_sp_logits.size() * 4u, 256));
        auto* d_sp_ids = static_cast<int32_t*>(arena.alloc(h_sp_ids.size() * 4u, 256));
        auto* d_sp_cnt = static_cast<uint32_t*>(arena.alloc(256u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(
            dflash2_kernels::topk_logprobs_scratch_floats(kRows, kTotalVocab, kTopK) * 4u, 256));
        auto* d_ids = static_cast<int32_t*>(arena.alloc(kRows * kTopK * 4u, 256));
        auto* d_lp = static_cast<float*>(arena.alloc(kRows * kTopK * 4u, 256));
        auto* d_lse = static_cast<float*>(arena.alloc(kRows * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_lo, h_lo.data(), h_lo.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp, h_sp_logits.data(), h_sp_logits.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp_ids, h_sp_ids.data(), h_sp_ids.size() * 4u, err), err.c_str());
        const uint32_t sp_n = kSupp;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp_cnt, &sp_n, 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::topk_logprobs(
                               d_lo, kRows, kVocab, kTopK, d_scr, d_ids, d_lp, nullptr, err,
                               d_sp, 0u, kSupp, d_sp_ids, d_sp_cnt, kTotalVocab, d_lse),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> got_ids(kRows * kTopK);
        std::vector<float> got_lse(kRows);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_ids, got_ids.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_lse.data(), d_lse, kRows * 4u, err), err.c_str());

        // Row 0 top-3 must be 10 (5.0), 300 (4.5), 20 (4.0) with ZERO duplicates!
        EXTENSA_ASSERT(got_ids[0] == 10 && got_ids[1] == 300 && got_ids[2] == 20);
        for (uint32_t a = 0; a < kTopK; ++a) {
            for (uint32_t b = a + 1u; b < kTopK; ++b) {
                EXTENSA_ASSERT(got_ids[a] != got_ids[b]);
            }
        }
        EXTENSA_ASSERT(std::isfinite(got_lse[0]) && got_lse[0] > 5.0f);
        std::printf("[PASS] stage2_topk_logprobs_dup_supp_guard (0 dups, lse=%.4f)\n", got_lse[0]);
    }

    // 3. GPU stochastic verification exactness: Block Verify vs Token Verify TVD, duplicate-ID q, zero residual, EOS!
    {
        // Construct a 2-step (V=3) Markov distribution over 4 tokens {10, 11, 12, 13}:
        // Target p1 = [0.45, 0.30, 0.15, 0.10], draft q1 = [0.60, 0.20, 0.15, 0.05]
        // Target p2(x1) varies by x1; draft q2(x1) differs so p1/q1 < 1 < p2/q2 occurs frequently!
        const int32_t toks[4] = {10, 11, 12, 13};
        const double p1[4] = {0.45, 0.30, 0.15, 0.10};
        const double q1[4] = {0.60, 0.20, 0.15, 0.05};
        const double p2[4][4] = {
            {0.50, 0.25, 0.15, 0.10},
            {0.20, 0.40, 0.25, 0.15},
            {0.10, 0.20, 0.50, 0.20},
            {0.25, 0.25, 0.25, 0.25},
        };
        const double q2[4][4] = {
            {0.35, 0.35, 0.20, 0.10},
            {0.30, 0.30, 0.20, 0.20},
            {0.20, 0.25, 0.35, 0.20},
            {0.40, 0.20, 0.20, 0.20},
        };

        auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(16u * 4u * sizeof(int32_t), 256));
        auto* d_tk_vals = static_cast<float*>(arena.alloc(16u * 4u * sizeof(float), 256));
        auto* d_dids = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
        auto* d_ddists = static_cast<DraftPosDist*>(arena.alloc(4u * sizeof(DraftPosDist), 256));
        auto* d_res = static_cast<kernels::VerifyAcceptResult*>(arena.alloc(sizeof(kernels::VerifyAcceptResult), 256));

        auto run_mc = [&](bool use_block, double& out_tvd, double& out_al) {
            constexpr uint32_t kTrials = 4000u;
            uint32_t cnt[4][4]{};
            uint64_t total_matched = 0;
            std::mt19937 rng(2026u);
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            auto draw_cat = [&](const double* ps) -> int {
                double u = uni(rng);
                for (int i = 0; i < 4; ++i) {
                    u -= ps[i];
                    if (u <= 0.0) return i;
                }
                return 3;
            };
            for (uint32_t t = 0; t < kTrials; ++t) {
                const int d0 = draw_cat(q1);
                const int d1 = draw_cat(q2[d0]);
                // Pack sorted target logits (T=1.0, top_p=1.0 -> exact probs p1, p2[d0], p2[d1])
                int32_t h_tk_ids[12];
                float h_tk_vals[12];
                auto pack_row = [&](int r, const double* ps) {
                    std::pair<float, int32_t> arr[4];
                    for (int i = 0; i < 4; ++i) arr[i] = {static_cast<float>(std::log(ps[i])), toks[i]};
                    std::sort(arr, arr + 4, [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (int i = 0; i < 4; ++i) {
                        h_tk_ids[r * 4 + i] = arr[i].second;
                        h_tk_vals[r * 4 + i] = arr[i].first;
                    }
                };
                pack_row(0, p1);
                pack_row(1, p2[d0]);
                pack_row(2, p2[d1]);

                DraftPosDist h_dd[2]{};
                // Deliberately split q1[0]=0.60 into TWO duplicate entries (0.35 + 0.25) to verify duplicate-ID sum!
                h_dd[0].count = 5u;
                h_dd[0].ids[0] = toks[0]; h_dd[0].probs[0] = 0.35f;
                h_dd[0].ids[1] = toks[0]; h_dd[0].probs[1] = 0.25f;
                h_dd[0].ids[2] = toks[1]; h_dd[0].probs[2] = static_cast<float>(q1[1]);
                h_dd[0].ids[3] = toks[2]; h_dd[0].probs[3] = static_cast<float>(q1[2]);
                h_dd[0].ids[4] = toks[3]; h_dd[0].probs[4] = static_cast<float>(q1[3]);
                h_dd[1].count = 4u;
                for (int i = 0; i < 4; ++i) {
                    h_dd[1].ids[i] = toks[i];
                    h_dd[1].probs[i] = static_cast<float>(q2[d0][i]);
                }
                int32_t h_dids[2] = {toks[d0], toks[d1]};
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_tk_ids, sizeof(h_tk_ids), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_tk_vals, sizeof(h_tk_vals), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, h_dids, sizeof(h_dids), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ddists, h_dd, sizeof(h_dd), err), err.c_str());

                EXTENSA_ASSERT_MSG(kernels::verify_accept_stochastic_batch(
                                       d_tk_ids, d_tk_vals, 3u, 4u, d_dids, d_ddists, true, use_block,
                                       1.0f, 1.0f, 1000ull + t, 10, 999, 998, d_res, nullptr, err),
                                   err.c_str());
                kernels::VerifyAcceptResult res{};
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(&res, d_res, sizeof(res), err), err.c_str());
                total_matched += res.matched_drafts;

                int x0 = -1, x1 = -1;
                if (res.matched_drafts == 2u) {
                    x0 = d0; x1 = d1;
                } else if (res.matched_drafts == 1u) {
                    x0 = d0; x1 = res.bonus_tok - 10;
                } else {
                    x0 = res.bonus_tok - 10;
                    x1 = draw_cat(p2[x0]);  // exact autoregressive continuation
                }
                EXTENSA_ASSERT(x0 >= 0 && x0 < 4 && x1 >= 0 && x1 < 4);
                cnt[x0][x1] += 1u;
            }
            double tvd = 0.0;
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    tvd += std::fabs(static_cast<double>(cnt[a][b]) / kTrials - p1[a] * p2[a][b]);
                }
            }
            out_tvd = 0.5 * tvd;
            out_al = 1.0 + static_cast<double>(total_matched) / kTrials;
        };

        double tvd_tok = 0.0, al_tok = 0.0, tvd_blk = 0.0, al_blk = 0.0;
        run_mc(false, tvd_tok, al_tok);
        run_mc(true, tvd_blk, al_blk);
        EXTENSA_ASSERT(tvd_tok < 0.035);
        EXTENSA_ASSERT(tvd_blk < 0.035);
        EXTENSA_ASSERT(al_blk > al_tok);  // Block Verify strictly beats Token Verify!

        // Test EOS truncation & zero-residual p==q edge case
        {
            int32_t h_tk_ids[8] = {999, 10, 11, 12, 10, 11, 12, 13};
            float h_tk_vals[8] = {10.0f, -10.0f, -10.0f, -10.0f, 10.0f, -10.0f, -10.0f, -10.0f};
            int32_t h_dids[2] = {999, 10};
            DraftPosDist h_dd[2]{};
            h_dd[0].count = 1u; h_dd[0].ids[0] = 999; h_dd[0].probs[0] = 1.0f;
            h_dd[1].count = 1u; h_dd[1].ids[0] = 10;  h_dd[1].probs[0] = 1.0f;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_tk_ids, sizeof(h_tk_ids), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_tk_vals, sizeof(h_tk_vals), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, h_dids, sizeof(h_dids), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ddists, h_dd, sizeof(h_dd), err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::verify_accept_stochastic_batch(
                                   d_tk_ids, d_tk_vals, 2u, 4u, d_dids, d_ddists, true, true,
                                   1.0f, 1.0f, 42ull, 5, 999, 998, d_res, nullptr, err),
                               err.c_str());
            kernels::VerifyAcceptResult res{};
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&res, d_res, sizeof(res), err), err.c_str());
            EXTENSA_ASSERT(res.stopped_on_eos == 1u && res.accepted == 1u && res.bonus_tok == -1);
        }

        std::printf("[PASS] stage2_block_verify_exact_tvd (tok_tvd=%.4f AL=%.3f | blk_tvd=%.4f AL=%.3f | dup-q & EOS exact)\n",
                    tvd_tok, al_tok, tvd_blk, al_blk);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage3_serial_gpu_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    std::mt19937 rng(30303u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. gemv_nvfp4_gate_up_swiglu_batch + gemv_bf16_pair_batch
    {
        const uint32_t B = 8u, R = 512u, C = 1024u;
        std::vector<uint16_t> h_g(R * C), h_u(R * C);
        std::vector<float> h_x(B * C);
        for (auto& v : h_g) v = f32_to_bf16(nd(rng));
        for (auto& v : h_u) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = nd(rng);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2ull, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2ull, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4ull, 256));
        auto* d_ref_g = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_ref_u = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_ref_out = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_fused_out = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        EXTENSA_ASSERT(d_g_bf16 && d_u_bf16 && d_x && d_ref_g && d_ref_u && d_ref_out && d_fused_out);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), R * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), R * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4ull, err), err.c_str());

        ops::Nvfp4Matrix g_m{}, u_m{};
        g_m.rows = u_m.rows = R;
        g_m.cols = u_m.cols = C;
        g_m.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 1), 256));
        g_m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 4), 256));
        g_m.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        u_m.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 1), 256));
        u_m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 4), 256));
        u_m.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_g_bf16, g_m.data, g_m.group_scales, g_m.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_u_bf16, u_m.data, u_m.group_scales, u_m.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(g_m, d_x, d_ref_g, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(u_m, d_x, d_ref_u, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::swiglu(d_ref_g, d_ref_u, d_ref_out, B * R, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_gate_up_swiglu_batch(g_m, u_m, d_x, d_fused_out, B, nullptr, err), err.c_str());

        std::vector<float> h_ref(B * R), h_got(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_ref_out, B * R * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_fused_out, B * R * 4ull, err), err.c_str());
        float max_diff_swiglu = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_diff_swiglu = std::max(max_diff_swiglu, std::fabs(h_ref[i] - h_got[i]));
        EXTENSA_ASSERT(max_diff_swiglu < 1e-4f);

        // gemv_bf16_pair_batch (B=7, rows=32, cols=2048)
        const uint32_t Bp = 7u, Rp = 32u, Cp = 2048u;
        std::vector<uint16_t> h_wa(Rp * Cp), h_wb(Rp * Cp);
        std::vector<float> h_xp(Bp * Cp);
        for (auto& v : h_wa) v = f32_to_bf16(nd(rng));
        for (auto& v : h_wb) v = f32_to_bf16(nd(rng));
        for (auto& v : h_xp) v = nd(rng);
        auto* d_wa = static_cast<uint16_t*>(arena.alloc(Rp * Cp * 2ull, 256));
        auto* d_wb = static_cast<uint16_t*>(arena.alloc(Rp * Cp * 2ull, 256));
        auto* d_xp = static_cast<float*>(arena.alloc(Bp * Cp * 4ull, 256));
        auto* d_ya_ref = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_yb_ref = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_ya_got = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_yb_got = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wa, h_wa.data(), Rp * Cp * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wb, h_wb.data(), Rp * Cp * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xp, h_xp.data(), Bp * Cp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_wa, d_xp, d_ya_ref, Bp, Rp, Cp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_wb, d_xp, d_yb_ref, Bp, Rp, Cp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_pair_batch(d_wa, d_wb, d_xp, d_ya_got, d_yb_got, Bp, Rp, Cp, nullptr, err), err.c_str());
        std::vector<float> ya_r(Bp * Rp), yb_r(Bp * Rp), ya_g(Bp * Rp), yb_g(Bp * Rp);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ya_r.data(), d_ya_ref, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yb_r.data(), d_yb_ref, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ya_g.data(), d_ya_got, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yb_g.data(), d_yb_got, Bp * Rp * 4ull, err), err.c_str());
        float max_diff_pair = 0.0f;
        for (size_t i = 0; i < ya_r.size(); ++i) {
            max_diff_pair = std::max(max_diff_pair, std::fabs(ya_r[i] - ya_g[i]));
            max_diff_pair = std::max(max_diff_pair, std::fabs(yb_r[i] - yb_g[i]));
        }
        EXTENSA_ASSERT(max_diff_pair < 1e-4f);
        std::printf("[PASS] stage3_nvfp4_gate_up_swiglu_and_bf16_pair (swiglu_diff=%.2e, pair_diff=%.2e)\n",
                    max_diff_swiglu, max_diff_pair);
    }

    // 2. Persistent 104-CTA fused Q6_32 lm_head argmax & top-64 exact parity vs gemv_q6_batch + argmax/topk_batch_f32
    {
        const uint32_t B = 7u, R = 16384u, C = 2048u, K = 64u;
        std::vector<uint16_t> h_w(static_cast<size_t>(R) * C);
        std::vector<float> h_x(static_cast<size_t>(B) * C);
        for (auto& v : h_w) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = nd(rng);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(160ull << 20, err), err.c_str());
        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(R) * C * 2ull, 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * C * 4ull, 256));
        auto* d_logits = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * R * 4ull, 256));
        auto* d_scratch = arena.alloc(1ull << 20, 256);
        auto* d_ref_arg = static_cast<int32_t*>(arena.alloc(B * 4ull, 256));
        auto* d_got_arg = static_cast<int32_t*>(arena.alloc(B * 4ull, 256));
        auto* d_ref_ids = static_cast<int32_t*>(arena.alloc(B * K * 4ull, 256));
        auto* d_ref_vals = static_cast<float*>(arena.alloc(B * K * 4ull, 256));
        auto* d_got_ids = static_cast<int32_t*>(arena.alloc(B * K * 4ull, 256));
        auto* d_got_vals = static_cast<float*>(arena.alloc(B * K * 4ull, 256));
        EXTENSA_ASSERT(d_w_bf16 && d_x && d_logits && d_scratch);

        ops::Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        q6.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 10) * 800ull, 256));
        q6.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w.data(), static_cast<uint64_t>(R) * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), static_cast<uint64_t>(B) * C * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6, d_x, d_logits, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::argmax_batch_f32(d_logits, B, R, d_scratch, d_ref_arg, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(q6, d_x, B, d_scratch, d_got_arg, nullptr, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::topk_batch_f32(d_logits, B, R, K, d_scratch, d_ref_ids, d_ref_vals, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(q6, d_x, B, K, d_scratch, d_got_ids, d_got_vals, nullptr, err), err.c_str());

        std::vector<int32_t> ref_arg(B), got_arg(B), ref_ids(B * K), got_ids(B * K);
        std::vector<float> ref_vals(B * K), got_vals(B * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_arg.data(), d_ref_arg, B * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg.data(), d_got_arg, B * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_ids.data(), d_ref_ids, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_got_ids, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_vals.data(), d_ref_vals, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_vals.data(), d_got_vals, B * K * 4ull, err), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT(ref_arg[b] == got_arg[b]);
            EXTENSA_ASSERT(got_ids[b * K] == got_arg[b]);
        }
        float max_vdiff = 0.0f;
        for (size_t i = 0; i < ref_ids.size(); ++i) {
            EXTENSA_ASSERT(ref_ids[i] == got_ids[i]);
            max_vdiff = std::max(max_vdiff, std::fabs(ref_vals[i] - got_vals[i]));
        }
        EXTENSA_ASSERT(max_vdiff == 0.0f);
        std::printf("[PASS] stage3_q6_lmhead_fused_argmax_topk (B=%u R=%u K=%u, 100%% bit-exact IDs & val_diff=%.2e)\n",
                    B, R, K, max_vdiff);
    }

    // 3. GDN 4-CTA/head, QSA Split-KV=2 + exp2f, and DFlash2 RoPE LUT + SWA Split-KV=2 parity
    {
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

        // 3a. GDN 4-CTA/head vs 1-CTA/head
        const uint32_t B = 6u, h_k = 16u, h_v = 32u, S_d = 128u;
        const uint32_t key_dim = h_k * S_d, qkv_stride = 2u * key_dim + h_v * S_d;
        const size_t state_n = static_cast<size_t>(h_v) * S_d * S_d;
        std::vector<float> h_st(state_n), h_qkv(B * qkv_stride), h_gate(B * h_v), h_beta(B * h_v),
                           h_z(B * h_v * S_d), h_gam(S_d);
        for (auto& v : h_st) v = nd(rng) * 0.1f;
        for (auto& v : h_qkv) v = nd(rng) * 0.1f;
        for (auto& v : h_gate) v = -std::fabs(nd(rng));
        for (auto& v : h_beta) v = 0.2f + 0.1f * std::fabs(nd(rng));
        for (auto& v : h_z) v = nd(rng);
        for (auto& v : h_gam) v = 1.0f + 0.1f * nd(rng);

        auto* d_st1 = static_cast<float*>(arena.alloc(state_n * 4ull, 256));
        auto* d_st2 = static_cast<float*>(arena.alloc(state_n * 4ull, 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(B * qkv_stride * 4ull, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(B * h_v * 4ull, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(B * h_v * 4ull, 256));
        auto* d_z = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(S_d * 4ull, 256));
        auto* d_out1 = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_out2 = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_raw = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st1, h_st.data(), state_n * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st2, h_st.data(), state_n * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv, h_qkv.data(), B * qkv_stride * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), B * h_v * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), B * h_v * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), B * h_v * S_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, h_gam.data(), S_d * 4ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st1, d_qkv, d_gate, d_beta, d_out1,
                                                         B, qkv_stride, key_dim, h_k, h_v, nullptr, err,
                                                         d_z, d_gam, 1e-6f, true, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st2, d_qkv, d_gate, d_beta, d_out2,
                                                         B, qkv_stride, key_dim, h_k, h_v, nullptr, err,
                                                         d_z, d_gam, 1e-6f, true, d_raw), err.c_str());
        std::vector<float> o1(B * h_v * S_d), o2(B * h_v * S_d), st1(state_n), st2(state_n);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(o1.data(), d_out1, o1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(o2.data(), d_out2, o2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(st1.data(), d_st1, st1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(st2.data(), d_st2, st2.size() * 4ull, err), err.c_str());
        float gdn_odiff = 0.0f, gdn_sdiff = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) gdn_odiff = std::max(gdn_odiff, std::fabs(o1[i] - o2[i]));
        for (size_t i = 0; i < st1.size(); ++i) gdn_sdiff = std::max(gdn_sdiff, std::fabs(st1[i] - st2[i]));
        EXTENSA_ASSERT(gdn_odiff < 1e-5f && gdn_sdiff < 1e-6f);

        // 3b. QSA Split-KV=2 vs single-CTA q4 window (base_pos=320, B=6)
        const int32_t base_pos = 320;
        const uint32_t seq_cap = static_cast<uint32_t>(base_pos) + B;
        const uint32_t qsa_hq = 16u, qsa_hkv = 2u, hd = 256u;
        std::vector<float> h_q(B * qsa_hq * hd), h_qfull(B * qsa_hq * 2u * hd);
        std::vector<int8_t> h_ki(seq_cap * qsa_hkv * hd), h_vi(seq_cap * qsa_hkv * hd);
        std::vector<uint16_t> h_ks(seq_cap * qsa_hkv * 4u), h_vs(seq_cap * qsa_hkv * 4u);
        for (auto& v : h_q) v = nd(rng);
        for (auto& v : h_qfull) v = nd(rng);
        for (auto& v : h_ki) v = static_cast<int8_t>(std::clamp(static_cast<int>(nd(rng) * 80.0f), -127, 127));
        for (auto& v : h_vi) v = static_cast<int8_t>(std::clamp(static_cast<int>(nd(rng) * 80.0f), -127, 127));
        for (auto& v : h_ks) v = 0x3400u;  // 0.25 in FP16
        for (auto& v : h_vs) v = 0x3400u;

        auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qf = static_cast<float*>(arena.alloc(h_qfull.size() * 4ull, 256));
        auto* d_ki = static_cast<int8_t*>(arena.alloc(h_ki.size(), 256));
        auto* d_vi = static_cast<int8_t*>(arena.alloc(h_vi.size(), 256));
        auto* d_ks = static_cast<uint16_t*>(arena.alloc(h_ks.size() * 2ull, 256));
        auto* d_vs = static_cast<uint16_t*>(arena.alloc(h_vs.size() * 2ull, 256));
        auto* d_qo1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qo2 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qsplit = static_cast<float*>(arena.alloc(1ull << 20, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qfull.data(), h_qfull.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ks, h_ks.data(), h_ks.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vs, h_vs.data(), h_vs.size() * 2ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(d_q, d_ki, d_ks, d_vi, d_vs, d_qf, d_qo1,
                                                                   base_pos, B, qsa_hq, qsa_hkv, hd, nullptr, err,
                                                                   nullptr, 0, {}, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(d_q, d_ki, d_ks, d_vi, d_vs, d_qf, d_qo2,
                                                                   base_pos, B, qsa_hq, qsa_hkv, hd, nullptr, err,
                                                                   nullptr, 0, {}, d_qsplit), err.c_str());
        std::vector<float> qo1(h_q.size()), qo2(h_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(qo1.data(), d_qo1, qo1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(qo2.data(), d_qo2, qo2.size() * 4ull, err), err.c_str());
        float qsa_diff = 0.0f;
        for (size_t i = 0; i < qo1.size(); ++i) qsa_diff = std::max(qsa_diff, std::fabs(qo1[i] - qo2[i]));
        EXTENSA_ASSERT(qsa_diff < 1e-4f);

        // 3c. DFlash2 SWA Split-KV=2 vs single-CTA q4 (T=8, pos=300, sw=256, ring_cap=256)
        const uint32_t dT = 8u, dn_q = 16u, dn_kv = 4u, dhd = 128u, dring = 256u;
        std::vector<float> hd_q(dT * dn_q * dhd);
        std::vector<uint16_t> hd_rk(dring * dn_kv * dhd), hd_rv(dring * dn_kv * dhd);
        for (auto& v : hd_q) v = nd(rng);
        for (auto& v : hd_rk) v = f32_to_bf16(nd(rng));
        for (auto& v : hd_rv) v = f32_to_bf16(nd(rng));
        auto* dd_q = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_rk = static_cast<uint16_t*>(arena.alloc(hd_rk.size() * 2ull, 256));
        auto* dd_rv = static_cast<uint16_t*>(arena.alloc(hd_rv.size() * 2ull, 256));
        auto* dd_o1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_o2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_rk, hd_rk.data(), hd_rk.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_rv, hd_rv.data(), hd_rv.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(dd_q, dd_rk, dd_rv, dd_o1,
                                                               dT, 300, 256u, dring, false, dn_q, dn_kv, dhd,
                                                               nullptr, err, nullptr, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(dd_q, dd_rk, dd_rv, dd_o2,
                                                               dT, 300, 256u, dring, false, dn_q, dn_kv, dhd,
                                                               nullptr, err, nullptr, d_qsplit), err.c_str());
        std::vector<float> do1(hd_q.size()), do2(hd_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(do1.data(), dd_o1, do1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(do2.data(), dd_o2, do2.size() * 4ull, err), err.c_str());
        float swa_diff = 0.0f;
        for (size_t i = 0; i < do1.size(); ++i) swa_diff = std::max(swa_diff, std::fabs(do1[i] - do2[i]));
        EXTENSA_ASSERT(swa_diff < 1e-4f);

        std::printf("[PASS] stage3_gdn_4cta_qsa_split2_dflash_swa_split2 (gdn=%.2e/%.2e, qsa=%.2e, swa=%.2e)\n",
                    gdn_odiff, gdn_sdiff, qsa_diff, swa_diff);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage4_r4_immutable_conv_ple_and_blas_ws() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. R4 GDN immutable conv verify + gdn_commit_conv_hist_all_layers exact parity across accepted=1..8
    {
        constexpr uint32_t kLayers = 4u, kW = 8u, kC = 1024u;
        const uint64_t stride_f = kC * 3u;
        std::vector<float> h_hist0(kLayers * stride_f);
        std::vector<float> h_in(kLayers * kW * kC);
        std::vector<float> h_w(kC * 4u);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_in) v = nd(rng);
        for (float& v : h_w) v = nd(rng);

        auto* d_hist_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_hist_imm = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_in = static_cast<float*>(arena.alloc(h_in.size() * 4ull, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        auto* d_out_imm = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_in, h_in.data(), h_in.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());

        for (uint32_t acc = 1u; acc <= kW; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_imm, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const float* in_l = d_in + static_cast<size_t>(l) * kW * kC;
                // Reference: mutable window of `acc` tokens
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref + l * stride_f, in_l, d_w, d_out_ref,
                                                                 acc, kC, nullptr, 0, 0, nullptr, err, true),
                                   err.c_str());
                // Immutable verify window of full kW=8 tokens (must leave d_hist_imm untouched!)
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_imm + l * stride_f, in_l, d_w, d_out_imm,
                                                                 kW, kC, nullptr, 0, 0, nullptr, err, false),
                                   err.c_str());
                std::vector<float> o_ref(acc * kC), o_imm(acc * kC);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_out_ref, o_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_imm.data(), d_out_imm, o_imm.size() * 4ull, err), err.c_str());
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    EXTENSA_ASSERT(o_ref[i] == o_imm[i]);
                }
            }
            // Verify d_hist_imm was untouched before commit
            std::vector<float> h_chk(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_chk.data(), d_hist_imm, h_chk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(h_chk == h_hist0);
            // Commit `acc` tokens across all layers in 1 launch
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_conv_hist_all_layers(
                                   d_hist_imm, stride_f, d_in, kLayers, kW, acc, kC, nullptr, err),
                               err.c_str());
            std::vector<float> hr(h_hist0.size()), hi(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_hist_ref, hr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_hist_imm, hi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(hr == hi);
        }
        std::printf("[PASS] stage4_r4_gdn_immutable_conv_commit (accepted=1..8, 0.00e+00 bit-exact)\n");
    }

    // 2. R4 PLE immutable conv verify + ple_commit_hist_window exact parity across accepted=1..8
    {
        constexpr uint32_t kW = 8u, kC = 1024u;
        std::vector<float> h_hist0(kC * 9u), h_norm(kW * kC), h_w(kC * 4u), h_gated(kW * kC), h_R(kW * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_gated) v = nd(rng);
        for (float& v : h_R) v = nd(rng);

        auto* d_hist_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_hist_imm = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4ull, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
        auto* d_gated = static_cast<float*>(arena.alloc(h_gated.size() * 4ull, 256));
        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R_imm = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gated, h_gated.data(), h_gated.size() * 4ull, err), err.c_str());

        for (uint32_t acc = 1u; acc <= kW; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_imm, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_imm, h_R.data(), h_R.size() * 4ull, err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_hist_ref, d_norm, d_w, d_gated, d_R_ref, kC, acc, nullptr, err,
                                   nullptr, 0, 0, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_hist_imm, d_norm, d_w, d_gated, d_R_imm, kC, kW, nullptr, err,
                                   nullptr, 0, 0, false),
                               err.c_str());
            std::vector<float> r_ref(acc * kC), r_imm(acc * kC), h_chk(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_imm.data(), d_R_imm, r_imm.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_chk.data(), d_hist_imm, h_chk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(r_ref == r_imm);
            EXTENSA_ASSERT(h_chk == h_hist0);

            EXTENSA_ASSERT_MSG(kernels::ple_commit_hist_window(d_hist_imm, d_norm, acc, kC, nullptr, err), err.c_str());
            std::vector<float> hr(h_hist0.size()), hi(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_hist_ref, hr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_hist_imm, hi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(hr == hi);
        }
        std::printf("[PASS] stage4_r4_ple_immutable_conv_commit (accepted=1..8, 0.00e+00 bit-exact)\n");
    }

    // 3. R7 BlasContext external borrowed workspace bind + GEMM + detach
    {
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        void* d_ws = arena.alloc(4ull << 20, 256);
        EXTENSA_ASSERT_MSG(blas.set_workspace(d_ws, 4ull << 20, err), err.c_str());
        constexpr uint32_t B = 16u, R = 64u, C = 128u;
        std::vector<uint16_t> h_w(R * C), h_x(B * C);
        for (auto& v : h_w) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = f32_to_bf16(nd(rng));
        auto* d_w = static_cast<uint16_t*>(arena.alloc(h_w.size() * 2ull, 256));
        auto* d_x = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
        auto* d_y = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_w, d_x, d_y, B, R, C, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
        std::printf("[PASS] stage4_r7_blas_borrowed_workspace (bind/gemm/detach clean)\n");
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage5_cpu_moe_and_device_plan() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Stage 5A: 2 MiB THP cudaHostRegister PinnedArena round-trip
    {
        PinnedArena pa;
        EXTENSA_ASSERT_MSG(pa.init(8ull << 20, true, err), err.c_str());
        EXTENSA_ASSERT(pa.is_pinned());
        EXTENSA_ASSERT(pa.host_base() != nullptr);
        EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(pa.host_base()) & ((2ull << 20) - 1ull)) == 0ull || !pa.is_thp_registered());
        std::memset(pa.host_base(), 0x5A, 4096u);
        VramArena va;
        EXTENSA_ASSERT_MSG(va.init(4096u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(va.base(), pa.host_base(), 4096u, err), err.c_str());
        uint8_t chk[4096]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(chk, va.base(), 4096u, err), err.c_str());
        EXTENSA_ASSERT(chk[0] == 0x5A && chk[4095] == 0x5A);
        std::printf("[PASS] stage5a_thp_pinned_arena (pinned=%d thp_reg=%d)\n",
                    pa.is_pinned() ? 1 : 0, pa.is_thp_registered() ? 1 : 0);
    }

    // 2. Stage 5A: CPU MoE fused Stage 56 determinism (0.00e+00 across 5 runs, K in {1,2,3,4,6})
    //    + Stage 5B: Device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped parity (mixed, all-hit, all-miss!)
    {
        constexpr uint32_t H = 256u, I = 128u, B = 8u, E = 256u, n_slots = 6u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(5555u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(16, 80);  // valid non-NaN UE4M3 scales
        std::normal_distribution<float> nd(0.0f, 0.3f);

        std::vector<uint8_t> h_slots(n_slots * slot_bytes, 0);
        for (uint32_t s = 0; s < n_slots; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            auto* m = reinterpret_cast<float*>(p + meta_off);
            for (int k = 0; k < 6; ++k) m[k] = 0.02f;
        }
        std::vector<float> h_x(B * H);
        for (float& v : h_x) v = nd(rng);

        // CPU determinism across K = 1, 2, 3, 4, 6
        const uint8_t* c_slots[5] = {
            h_slots.data() + 0 * slot_bytes,
            h_slots.data() + 1 * slot_bytes,
            h_slots.data() + 2 * slot_bytes,
            h_slots.data() + 3 * slot_bytes,
            h_slots.data() + 4 * slot_bytes,
        };
        const uint32_t c_cnt[5] = {6u, 4u, 3u, 2u, 1u};
        const uint32_t c_off[5] = {0u, 6u, 10u, 13u, 15u};
        const uint32_t c_ptok[16] = {0, 1, 2, 3, 4, 5, 1, 2, 5, 7, 0, 4, 6, 3, 7, 2};
        float c_pw[16];
        for (int i = 0; i < 16; ++i) c_pw[i] = 0.125f + 0.01f * i;

        ops::CpuNvfp4Pool pool;
        pool.init(8);
        std::vector<float> out_ref(B * H, 0.0f), out_cur(B * H, 0.0f);
        pool.run_grouped_misses(c_slots, c_off, c_cnt, 5u, c_ptok, c_pw, h_x.data(), out_ref.data(),
                                B, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
        for (int it = 0; it < 5; ++it) {
            std::fill(out_cur.begin(), out_cur.end(), -999.0f);
            pool.run_grouped_misses(c_slots, c_off, c_cnt, 5u, c_ptok, c_pw, h_x.data(), out_cur.data(),
                                    B, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            EXTENSA_ASSERT(out_cur == out_ref);
        }
        pool.shutdown();

        // Device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped vs direct host-packed path
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
        auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
        auto* d_inter = static_cast<float*>(arena.alloc(B * 8u * I * 4ull, 256));
        auto* d_out_dir = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_out_ind = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_rids = static_cast<int32_t*>(arena.alloc(B * 8u * 4ull, 256));
        auto* d_rw = static_cast<float*>(arena.alloc(B * 8u * 4ull, 256));
        auto* d_map = static_cast<int32_t*>(arena.alloc(E * 4ull, 256));
        auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(256u * sizeof(uint8_t*), 256));
        auto* d_uoff = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_ptok = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(256u * 4ull, 256));
        auto* d_num_u = static_cast<uint32_t*>(arena.alloc(256u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        std::vector<int32_t> h_rids(B * 8u);
        std::vector<float> h_rw(B * 8u);
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t k = 0; k < 8u; ++k) {
                h_rids[t * 8u + k] = static_cast<int32_t>((t * 3u + k * 5u) % 12u);
                h_rw[t * 8u + k] = 0.125f;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rids, h_rids.data(), h_rids.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw, h_rw.data(), h_rw.size() * 4ull, err), err.c_str());

        // Case A: Mixed hits (experts 0..5 resident in slots 0..5, experts 6..11 misses)
        std::vector<int32_t> h_map(E, -1);
        for (uint32_t s = 0; s < n_slots; ++s) h_map[s] = static_cast<int32_t>(s);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_map, h_map.data(), E * 4ull, err), err.c_str());

        // Build direct host-packed reference
        std::vector<const uint8_t*> hu_slots;
        std::vector<uint32_t> hu_off, hu_cnt, hp_tok;
        std::vector<float> hp_w;
        for (uint32_t e = 0; e < n_slots; ++e) {
            uint32_t off0 = static_cast<uint32_t>(hp_tok.size());
            uint32_t cnt = 0;
            for (uint32_t i = 0; i < B * 8u; ++i) {
                if (h_rids[i] == static_cast<int32_t>(e)) {
                    hp_tok.push_back(i >> 3);
                    hp_w.push_back(h_rw[i]);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                hu_slots.push_back(d_cache + static_cast<uint64_t>(e) * slot_bytes);
                hu_off.push_back(off0);
                hu_cnt.push_back(cnt);
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, hu_slots.data(), hu_slots.size() * sizeof(uint8_t*), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, hu_off.data(), hu_off.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, hu_cnt.data(), hu_cnt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, hp_tok.data(), hp_tok.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, hp_w.data(), hp_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, static_cast<uint32_t>(hu_slots.size()),
                               d_ptok, d_pw, d_x, d_inter, d_out_dir, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, false),
                           err.c_str());

        // Run device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped!
        EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(
                               d_rids, d_rw, d_map, d_cache, slot_bytes, B,
                               d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_num_u, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, B * 8u,
                               d_ptok, d_pw, d_x, d_inter, d_out_ind, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, true, d_num_u),
                           err.c_str());
        std::vector<float> odir(B * H), oind(B * H);
        uint32_t got_nu = 0;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(odir.data(), d_out_dir, odir.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oind.data(), d_out_ind, oind.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got_nu, d_num_u, 4u, err), err.c_str());
        EXTENSA_ASSERT(got_nu == hu_slots.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < odir.size(); ++i) max_diff = std::max(max_diff, std::fabs(odir[i] - oind[i]));
        EXTENSA_ASSERT(max_diff < 1e-4f);

        // Case B: All-miss (all entries -1 -> *d_num_u == 0 and exact zero output!)
        std::fill(h_map.begin(), h_map.end(), -1);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_map, h_map.data(), E * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(
                               d_rids, d_rw, d_map, d_cache, slot_bytes, B,
                               d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_num_u, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, B * 8u,
                               d_ptok, d_pw, d_x, d_inter, d_out_ind, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, true, d_num_u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got_nu, d_num_u, 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oind.data(), d_out_ind, oind.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(got_nu == 0u);
        for (float v : oind) EXTENSA_ASSERT(v == 0.0f);

        std::printf("[PASS] stage5_cpu_determinism_and_device_moe_plan (cpu=0.00e+00x5, plan_diff=%.2e, all_miss=0)\n",
                    max_diff);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage6_sam_v16_and_vram_idx_pool() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    std::mt19937 rng(6666u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Stage 6A: V=16 immutable GDN conv & PLE commits across accepted in {1, 5, 9, 12, 16} (0.00e+00 bit-exact!)
    {
        constexpr uint32_t kLayers = 2u, kW = 16u, kC = 512u;
        const uint64_t gdn_stride = kC * 3u;
        std::vector<float> h_gh0(kLayers * gdn_stride), h_gin(kLayers * kW * kC), h_gw(kC * 4u);
        std::vector<float> h_ph0(kC * 9u), h_pn(kW * kC), h_pw(kC * 4u), h_pg(kW * kC), h_pR(kW * kC);
        for (float& v : h_gh0) v = nd(rng);
        for (float& v : h_gin) v = nd(rng);
        for (float& v : h_gw) v = nd(rng);
        for (float& v : h_ph0) v = nd(rng);
        for (float& v : h_pn) v = nd(rng);
        for (float& v : h_pw) v = nd(rng);
        for (float& v : h_pg) v = nd(rng);
        for (float& v : h_pR) v = nd(rng);

        auto* d_gh_ref = static_cast<float*>(arena.alloc(h_gh0.size() * 4ull, 256));
        auto* d_gh_imm = static_cast<float*>(arena.alloc(h_gh0.size() * 4ull, 256));
        auto* d_gin = static_cast<float*>(arena.alloc(h_gin.size() * 4ull, 256));
        auto* d_gw = static_cast<float*>(arena.alloc(h_gw.size() * 4ull, 256));
        auto* d_gout = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        auto* d_ph_ref = static_cast<float*>(arena.alloc(h_ph0.size() * 4ull, 256));
        auto* d_ph_imm = static_cast<float*>(arena.alloc(h_ph0.size() * 4ull, 256));
        auto* d_pn = static_cast<float*>(arena.alloc(h_pn.size() * 4ull, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(h_pw.size() * 4ull, 256));
        auto* d_pg = static_cast<float*>(arena.alloc(h_pg.size() * 4ull, 256));
        auto* d_pR = static_cast<float*>(arena.alloc(h_pR.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gin, h_gin.data(), h_gin.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gw, h_gw.data(), h_gw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pn, h_pn.data(), h_pn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw.data(), h_pw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg, h_pg.data(), h_pg.size() * 4ull, err), err.c_str());

        for (uint32_t acc : {1u, 5u, 9u, 12u, 16u}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gh_ref, h_gh0.data(), h_gh0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gh_imm, h_gh0.data(), h_gh0.size() * 4ull, err), err.c_str());
            for (uint32_t l = 0; l < kLayers; ++l) {
                const float* in_l = d_gin + static_cast<size_t>(l) * kW * kC;
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_gh_ref + l * gdn_stride, in_l, d_gw, d_gout,
                                                                 acc, kC, nullptr, 0, 0, nullptr, err, true),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_gh_imm + l * gdn_stride, in_l, d_gw, d_gout,
                                                                 kW, kC, nullptr, 0, 0, nullptr, err, false),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_conv_hist_all_layers(
                                   d_gh_imm, gdn_stride, d_gin, kLayers, kW, acc, kC, nullptr, err),
                               err.c_str());
            std::vector<float> gr(h_gh0.size()), gi(h_gh0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gr.data(), d_gh_ref, gr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gi.data(), d_gh_imm, gi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(gr == gi);

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ph_ref, h_ph0.data(), h_ph0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ph_imm, h_ph0.data(), h_ph0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pR, h_pR.data(), h_pR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_ph_ref, d_pn, d_pw, d_pg, d_pR, kC, acc, nullptr, err, nullptr, 0, 0, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_ph_imm, d_pn, d_pw, d_pg, d_pR, kC, kW, nullptr, err, nullptr, 0, 0, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_commit_hist_window(d_ph_imm, d_pn, acc, kC, nullptr, err), err.c_str());
            std::vector<float> pr(h_ph0.size()), pi(h_ph0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(pr.data(), d_ph_ref, pr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(pi.data(), d_ph_imm, pi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(pr == pi);
        }
        std::printf("[PASS] stage6a_v16_immutable_conv_ple_commit (V=16, acc in {1,5,9,12,16}, 0.00e+00)\n");
    }

    // 2. Stage 6B (SPEC-16 12A): Compact VRAM idx_pages parity for BOTH B=16 window and B=1 single-token select!
    {
        constexpr uint32_t kPages = 4u, kLayer = 3u, kIdxH = 4u, kIdxD = 128u, kRot = 64u;
        constexpr uint32_t kBlocks = kPages * 256u;  // 1024 blocks = 4096 tokens > budget=2048
        constexpr int32_t kBasePos = 4080;
        constexpr uint32_t kBatch = 16u;
        constexpr int32_t kBudget = 2048;

        std::vector<float> h_flat_pk(kBlocks * kIdxD);
        for (float& v : h_flat_pk) v = nd(rng);
        std::vector<float> h_qk(kBatch * 640u), h_qln(kIdxD);
        for (float& v : h_qk) v = nd(rng);
        for (float& v : h_qln) v = 1.0f + 0.1f * nd(rng);

        auto* d_flat_pk = static_cast<float*>(arena.alloc(h_flat_pk.size() * 4ull, 256));
        auto* d_qk = static_cast<float*>(arena.alloc(h_qk.size() * 4ull, 256));
        auto* d_qln = static_cast<float*>(arena.alloc(h_qln.size() * 4ull, 256));
        auto* d_scores = static_cast<float*>(arena.alloc(8ull * (kBlocks + 64u) * 4ull, 256));
        auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(kBatch * kBudget * 4ull, 256));
        auto* d_cells_vram = static_cast<int32_t*>(arena.alloc(kBatch * kBudget * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_flat_pk, h_flat_pk.data(), h_flat_pk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qk, h_qk.data(), h_qk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4ull, err), err.c_str());

        // Allocate 4 compact VRAM idx_pages (simulating spilled cold KV pages!)
        uint8_t* h_dummy_kv[kPages]{};
        uint8_t* h_idx_p[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_dummy_kv[p] = reinterpret_cast<uint8_t*>(0x1000);  // never dereferenced when idx_pages[p] != nullptr!
            h_idx_p[p] = static_cast<uint8_t*>(arena.alloc(KV::kIdxPageBytes, 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(h_idx_p[p] + kLayer * KV::kIdxLayerStride,
                                             h_flat_pk.data() + p * 256u * kIdxD,
                                             KV::kIdxLayerStride, err),
                               err.c_str());
        }
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto* d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ptrs, h_dummy_kv, sizeof(h_dummy_kv), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_p, sizeof(h_idx_p), err), err.c_str());
        KV kv_vram_idx{d_kv_ptrs, kLayer, d_idx_ptrs};

        const uint32_t s_stride = kBlocks + 16u;
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_qk, 640u, d_qln, d_flat_pk, d_scores, s_stride, d_cells_ref,
                               kBasePos, kBatch, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, {}),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_qk, 640u, d_qln, nullptr, d_scores, s_stride, d_cells_vram,
                               kBasePos, kBatch, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, kv_vram_idx),
                           err.c_str());
        std::vector<int32_t> cref(kBatch * kBudget), cvram(kBatch * kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(cref.data(), d_cells_ref, cref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(cvram.data(), d_cells_vram, cvram.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(cref == cvram);

        // Also test single-token qsa_indexer_select routed through tiled+radix with kv_vram_idx!
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(
                               d_qk, d_qln, nullptr, d_scores, d_cells_vram,
                               kBasePos, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, kv_vram_idx),
                           err.c_str());
        std::vector<int32_t> c1(kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c1.data(), d_cells_vram, c1.size() * 4ull, err), err.c_str());
        for (int32_t i = 0; i < kBudget; ++i) EXTENSA_ASSERT(c1[i] == cref[i]);

        std::printf("[PASS] stage6b_vram_idx_pool_and_b16_select (B=16 & B=1, 100%% exact cell IDs)\n");
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_top3_vk_igpu_nvfp4_parity() {
    using namespace extensa;
    using S = models::qwen4_moe::Qwen4A3BShape;
    PinnedArena arena;
    std::string err;
    constexpr uint32_t kNumExp = 16u;
    const uint64_t bytes = align_up(static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes, 2ull << 20);
    EXTENSA_ASSERT_MSG(arena.init(bytes, /*gpu_mapped=*/true, err), err.c_str());

    std::mt19937 rng(777);
    uint8_t* base = arena.host_base();
    for (uint32_t e = 0; e < kNumExp; ++e) {
        uint8_t* ep = base + static_cast<size_t>(e) * S::kExpertSlotBytes;
        for (size_t i = 0; i < S::kMetaOff; i += 4) {
            uint32_t v = rng();
            std::memcpy(ep + i, &v, 4);
        }
        auto fix_sc = [&](uint64_t off, uint64_t sz) {
            for (uint64_t i = 0; i < sz; ++i) ep[off + i] = static_cast<uint8_t>(0x24 + (ep[off + i] & 0x17));
        };
        fix_sc(S::kGateScaleOff, S::kGateScaleBytes);
        fix_sc(S::kUpScaleOff, S::kUpScaleBytes);
        fix_sc(S::kDownScaleOff, S::kDownScaleBytes);
        float meta[6] = {1.0f, 0.02f, 1.0f, 0.02f, 1.0f, 0.02f};
        std::memcpy(ep + S::kMetaOff, meta, sizeof(meta));
    }

    ops::VkIgpuNvfp4 igpu;
    std::string info;
    if (!igpu.init(arena.host_base(), arena.capacity(), info)) {
        std::printf("[PASS] top3_vk_igpu_nvfp4_parity (skipped cleanly: %s)\n", info.c_str());
        return;
    }

    ops::CpuNvfp4Pool cpu;
    cpu.init(8);
    constexpr uint32_t kB = 8u;
    constexpr uint32_t kU = 12u;
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> h_x(kB * S::kHiddenSize);
    for (float& v : h_x) v = ud(rng);

    const uint8_t* ptrs[kU]{};
    uint32_t uoff[kU]{}, ucnt[kU]{}, ptok[kU * 2]{};
    float pw[kU * 2]{};
    uint32_t pcur = 0;
    for (uint32_t u = 0; u < kU; ++u) {
        ptrs[u] = base + static_cast<size_t>(u) * S::kExpertSlotBytes;
        uoff[u] = pcur;
        ucnt[u] = 2u;
        for (uint32_t k = 0; k < 2u; ++k) {
            ptok[pcur] = (u + k) % kB;
            pw[pcur] = 0.15f + 0.05f * static_cast<float>(k);
            ++pcur;
        }
    }

    std::vector<float> y_cpu(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(ptrs, uoff, ucnt, kU, ptok, pw, h_x.data(), y_cpu.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff,
                           S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);

    // 1. Full iGPU parity vs CPU AVX-VNNI
    std::vector<float> y_igpu(kB * S::kHiddenSize, 0.0f);
    EXTENSA_ASSERT(igpu.submit_grouped_misses(ptrs, uoff, ucnt, kU, ptok, pw, h_x.data(), kB));
    EXTENSA_ASSERT(igpu.wait_and_accum(y_igpu.data(), kB, S::kHiddenSize, /*overwrite=*/true));

    // 2. Hybrid 50/50 split parity vs CPU AVX-VNNI
    std::vector<float> y_hyb(kB * S::kHiddenSize, 0.0f);
    constexpr uint32_t kUg = 5u;
    EXTENSA_ASSERT(igpu.submit_grouped_misses(ptrs, uoff, ucnt, kUg, ptok, pw, h_x.data(), kB));
    cpu.run_grouped_misses(ptrs + kUg, uoff + kUg, ucnt + kUg, kU - kUg, ptok, pw, h_x.data(), y_hyb.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff,
                           S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT(igpu.wait_and_accum(y_hyb.data(), kB, S::kHiddenSize, /*overwrite=*/false));

    auto rel_l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    const double r_full = rel_l2(y_igpu, y_cpu);
    const double r_hyb = rel_l2(y_hyb, y_cpu);
    if (!(r_full < 0.025 && r_hyb < 0.02)) {
        std::fprintf(stderr, "[FAIL] top3_vk_igpu_nvfp4_parity (%s | full_rel=%.4f, hyb_rel=%.4f)\n",
                     info.c_str(), r_full, r_hyb);
    }
    EXTENSA_ASSERT(r_full < 0.025 && r_hyb < 0.02);
    igpu.release();
    std::printf("[PASS] top3_vk_igpu_nvfp4_parity (%s | full_rel=%.4f, hyb_rel=%.4f)\n",
                igpu.device_name().empty() ? info.c_str() : igpu.device_name().c_str(), r_full, r_hyb);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_phase14a_dense_nvfp4_kernels();

void test_top3_branching_tree_verify() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. PLE dilated conv + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8, fork at t=0!)
    {
        constexpr uint32_t kC = 256u, kVA = 5u, kVB = 3u, kV = kVA + kVB;
        std::vector<float> h_hist0(kC * 9u), h_norm(kV * kC), h_w(kC * 4u), h_gated(kV * kC), h_R0(kV * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_gated) v = nd(rng);
        for (float& v : h_R0) v = nd(rng);

        // Build serial Branch B inputs [0, V_A, V_A+1, V_A+2]
        constexpr uint32_t kAccB = 1u + kVB;
        std::vector<float> h_norm_b(kAccB * kC), h_gated_b(kAccB * kC), h_R_b(kAccB * kC);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_norm_b.data() + k * kC, h_norm.data() + row * kC, kC * 4u);
            std::memcpy(h_gated_b.data() + k * kC, h_gated.data() + row * kC, kC * 4u);
            std::memcpy(h_R_b.data() + k * kC, h_R0.data() + row * kC, kC * 4u);
        }

        auto* d_h_tree = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_h_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_norm_b = static_cast<float*>(arena.alloc(h_norm_b.size() * 4u, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4u, 256));
        auto* d_g = static_cast<float*>(arena.alloc(h_gated.size() * 4u, 256));
        auto* d_g_b = static_cast<float*>(arena.alloc(h_gated_b.size() * 4u, 256));
        auto* d_R_tree = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));
        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R_b.size() * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_tree, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_ref, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm_b, h_norm_b.data(), h_norm_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g, h_gated.data(), h_gated.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g_b, h_gated_b.data(), h_gated_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_tree, h_R0.data(), h_R0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_ref, h_R_b.data(), h_R_b.size() * 4u, err));

        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_tree, d_norm, d_w, d_g, d_R_tree, kC, kV, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/false, /*branch_split=*/kVA));
        EXTENSA_ASSERT(K::ple_commit_hist_window(d_h_tree, d_norm, kAccB, kC, nullptr, err, /*branch_b_start=*/kVA));
        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_ref, d_norm_b, d_w, d_g_b, d_R_ref, kC, kAccB, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/true, 0u));

        std::vector<float> r_tree(kV * kC), r_ref(kAccB * kC), h_tree(kC * 9u), h_ref(kC * 9u);
        EXTENSA_ASSERT(cuda_copy_d2h(r_tree.data(), d_R_tree, r_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_tree.data(), d_h_tree, h_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_ref.data(), d_h_ref, h_ref.size() * 4u, err));
        float max_d = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t c = 0; c < kC; ++c) max_d = std::max(max_d, std::fabs(r_tree[row * kC + c] - r_ref[k * kC + c]));
        }
        for (size_t i = 0; i < h_tree.size(); ++i) max_d = std::max(max_d, std::fabs(h_tree[i] - h_ref[i]));
        EXTENSA_ASSERT(max_d < 1e-6f);
    }

    // 2. GDN conv + 4-CTA recurrent + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHK = 4u, kHV = 8u, kS = 128u, kKD = kHK * kS, kVD = kHV * kS, kQKV = 2u * kKD + kVD;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        std::vector<float> h_st0(kHV * kS * kS), h_ch0(kQKV * 3u), h_cw(kQKV * 4u), h_cin(kV * kQKV);
        std::vector<float> h_gate(kV * kHV), h_beta(kV * kHV);
        for (float& v : h_st0) v = nd(rng) * 0.2f;
        for (float& v : h_ch0) v = nd(rng);
        for (float& v : h_cw) v = nd(rng);
        for (float& v : h_cin) v = nd(rng);
        for (float& v : h_gate) v = -0.2f - std::fabs(nd(rng)) * 0.3f;
        for (float& v : h_beta) v = 0.1f + 0.3f * std::fabs(nd(rng));

        std::vector<float> h_cin_b(kAccB * kQKV), h_gate_b(kAccB * kHV), h_beta_b(kAccB * kHV);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_cin_b.data() + k * kQKV, h_cin.data() + row * kQKV, kQKV * 4u);
            std::memcpy(h_gate_b.data() + k * kHV, h_gate.data() + row * kHV, kHV * 4u);
            std::memcpy(h_beta_b.data() + k * kHV, h_beta.data() + row * kHV, kHV * 4u);
        }

        auto* d_st_t = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st_r = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_ch_t = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_ch_r = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4u, 256));
        auto* d_cin = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_cin_b = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_qkv_t = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_r = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_gate_t = static_cast<float*>(arena.alloc(h_gate.size() * 4u, 256));
        auto* d_beta_t = static_cast<float*>(arena.alloc(h_beta.size() * 4u, 256));
        auto* d_gate_r = static_cast<float*>(arena.alloc(h_gate_b.size() * 4u, 256));
        auto* d_beta_r = static_cast<float*>(arena.alloc(h_beta_b.size() * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kVD * 4u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_r, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_r, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin, h_cin.data(), h_cin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin_b, h_cin_b.data(), h_cin_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_t, h_gate.data(), h_gate.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_t, h_beta.data(), h_beta.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_r, h_gate_b.data(), h_gate_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_r, h_beta_b.data(), h_beta_b.size() * 4u, err));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_t, d_cin, d_cw, d_qkv_t, kV, kQKV, nullptr, 0, 0, nullptr, err, false, kVA));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_t, d_qkv_t, d_gate_t, d_beta_t, d_out_t, kV, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/false, d_scr, kVA));
        EXTENSA_ASSERT(K::gdn_commit_all_layers(d_st_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t, 1u, kV, kAccB,
                                                kQKV, kKD, kHK, kHV, nullptr, err, kVA));
        EXTENSA_ASSERT(K::gdn_commit_conv_hist_all_layers(d_ch_t, h_ch0.size(), d_cin, 1u, kV, kAccB, kQKV, nullptr, err, kVA));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_r, d_cin_b, d_cw, d_qkv_r, kAccB, kQKV, nullptr, 0, 0, nullptr, err, true, 0u));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_r, d_qkv_r, d_gate_r, d_beta_r, d_out_r, kAccB, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/true, d_scr, 0u));

        std::vector<float> o_t(kV * kVD), o_r(kAccB * kVD), s_t(h_st0.size()), s_r(h_st0.size()), c_t(h_ch0.size()), c_r(h_ch0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_t.data(), d_st_t, s_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_r.data(), d_st_r, s_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_t.data(), d_ch_t, c_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_r.data(), d_ch_r, c_r.size() * 4u, err));

        float max_o = 0.0f, max_s = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kVD; ++j) max_o = std::max(max_o, std::fabs(o_t[row * kVD + j] - o_r[k * kVD + j]));
        }
        for (size_t i = 0; i < s_t.size(); ++i) max_s = std::max(max_s, std::fabs(s_t[i] - s_r[i]));
        for (size_t i = 0; i < c_t.size(); ++i) max_s = std::max(max_s, std::fabs(c_t[i] - c_r[i]));
        EXTENSA_ASSERT(max_o < 1e-5f && max_s < 1e-5f);
    }

    // 3. QSA dense tree attention + Branch B KV compaction parity (base_pos=300, V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHQ = 16u, kHKV = 2u, kHD = 256u, kRot = 64u;
        constexpr int32_t kBase = 300;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        constexpr uint32_t kCap = 320u;

        std::vector<int8_t> h_k0(kCap * kHKV * kHD), h_v0(kCap * kHKV * kHD);
        std::vector<uint16_t> h_ks0(kCap * kHKV * 4u), h_vs0(kCap * kHKV * 4u);
        std::uniform_int_distribution<int> id(-64, 64);
        for (int8_t& b : h_k0) b = static_cast<int8_t>(id(rng));
        for (int8_t& b : h_v0) b = static_cast<int8_t>(id(rng));
        for (uint16_t& s : h_ks0) s = 0x3000u;  // small positive FP16 scale
        for (uint16_t& s : h_vs0) s = 0x3000u;

        std::vector<float> h_qf(kV * kHQ * 2u * kHD), h_ki(kV * kHKV * kHD), h_vi(kV * kHKV * kHD);
        std::vector<float> h_qn(kHD, 1.0f), h_kn(kHD, 1.0f);
        for (float& v : h_qf) v = nd(rng);
        for (float& v : h_ki) v = nd(rng);
        for (float& v : h_vi) v = nd(rng);

        std::vector<float> h_qf_b(kAccB * kHQ * 2u * kHD), h_ki_b(kAccB * kHKV * kHD), h_vi_b(kAccB * kHKV * kHD);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_qf_b.data() + k * kHQ * 2u * kHD, h_qf.data() + row * kHQ * 2u * kHD, kHQ * 2u * kHD * 4u);
            std::memcpy(h_ki_b.data() + k * kHKV * kHD, h_ki.data() + row * kHKV * kHD, kHKV * kHD * 4u);
            std::memcpy(h_vi_b.data() + k * kHKV * kHD, h_vi.data() + row * kHKV * kHD, kHKV * kHD * 4u);
        }

        auto* d_kt = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vt = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_kst = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vst = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_kr = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vr = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_ksr = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vsr = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4u, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4u, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4u, 256));
        auto* d_qfb = static_cast<float*>(arena.alloc(h_qf_b.size() * 4u, 256));
        auto* d_kib = static_cast<float*>(arena.alloc(h_ki_b.size() * 4u, 256));
        auto* d_vib = static_cast<float*>(arena.alloc(h_vi_b.size() * 4u, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_qo_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_qo_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_split = static_cast<float*>(arena.alloc(kV * kHQ * 2u * 258u * 4u, 256));

        EXTENSA_ASSERT(cuda_copy_h2d(d_kt, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vt, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kst, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vst, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kr, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vr, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ksr, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vsr, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qfb, h_qf_b.data(), h_qf_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kib, h_ki_b.data(), h_ki_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vib, h_vi_b.data(), h_vi_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qn, h_qn.data(), kHD * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), kHD * 4u, err));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qf, d_ki, d_vi, d_qn, d_kn, d_qo_t, d_kt, d_kst, d_vt, d_vst,
                                                      kBase, kV, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, kVA));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_t, d_kt, d_kst, d_vt, d_vst, d_qf, d_out_t,
                                                         kBase, kV, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, kVA));
        EXTENSA_ASSERT(K::qsa_compact_branch_b_kv(d_kt, d_kst, d_vt, d_vst, kBase, kVA, kVB, kHKV, kHD, nullptr, err, {}));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qfb, d_kib, d_vib, d_qn, d_kn, d_qo_r, d_kr, d_ksr, d_vr, d_vsr,
                                                      kBase, kAccB, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, 0u));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_r, d_kr, d_ksr, d_vr, d_vsr, d_qfb, d_out_r,
                                                         kBase, kAccB, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, 0u));

        std::vector<float> o_t(kV * kHQ * kHD), o_r(kAccB * kHQ * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        float max_qsa = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kHQ * kHD; ++j) {
                max_qsa = std::max(max_qsa, std::fabs(o_t[row * kHQ * kHD + j] - o_r[k * kHQ * kHD + j]));
            }
        }
        // Verify compacted KV slots [kBase .. kBase + kAccB - 1] match reference bit-for-bit!
        std::vector<int8_t> kt_h(h_k0.size()), kr_h(h_k0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(kt_h.data(), d_kt, kt_h.size(), err));
        EXTENSA_ASSERT(cuda_copy_d2h(kr_h.data(), d_kr, kr_h.size(), err));
        for (uint32_t p = kBase; p < kBase + kAccB; ++p) {
            const size_t off = static_cast<size_t>(p) * kHKV * kHD;
            EXTENSA_ASSERT(std::memcmp(kt_h.data() + off, kr_h.data() + off, kHKV * kHD) == 0);
        }
        EXTENSA_ASSERT(max_qsa < 1e-5f);
    }

    std::printf("[PASS] top3_branching_tree_verify (PLE=0.00e+00, GDN_4CTA<1e-5, QSA_split2+compact=exact)\n");
    test_phase14a_dense_nvfp4_kernels();
}

static void test_phase14a_dense_nvfp4_kernels() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::printf("[SKIP] phase14a_dense_nvfp4_kernels (no CUDA device)\n");
        return;
    }

    auto fill_det = [](std::vector<float>& v, uint32_t seed, float scale) {
        uint64_t st = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ull;
        for (float& x : v) {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const uint32_t r0 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const uint32_t r1 = static_cast<uint32_t>((st * 0x2545F4914F6CDD1Dull) >> 32);
            // Approximate Gaussian via sum of 2 uniforms - 1
            const float u0 = static_cast<float>(r0 & 0xFFFFu) / 32768.0f - 1.0f;
            const float u1 = static_cast<float>(r1 & 0xFFFFu) / 32768.0f - 1.0f;
            x = (u0 + u1) * 0.5f * scale;
        }
    };
    auto to_bf16_vec = [](const std::vector<float>& src) {
        std::vector<uint16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_bf16(src[i]);
        return dst;
    };
    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            EXTENSA_ASSERT_MSG(std::isfinite(a[i]) && std::isfinite(b[i]), "NaN/Inf detected in Phase 14A output");
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    };

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());
    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. NVFP4 MSE packer vs Four-over-Six packer: strictly <= MSE, zero NaN scales!
    {
        constexpr uint32_t R = 512u, C = 2048u;
        std::vector<float> h_w(static_cast<size_t>(R) * C);
        fill_det(h_w, 1401u, 0.25f);
        auto h_w16 = to_bf16_vec(h_w);

        auto* d_w16 = static_cast<uint16_t*>(arena.alloc(h_w16.size() * 2u, 256));
        auto* d_d46 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        auto* d_g46 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        auto* d_r46 = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        auto* d_dmse = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        auto* d_gmse = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        auto* d_rmse = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        auto* d_f32_46 = static_cast<float*>(arena.alloc(h_w.size() * sizeof(float), 256));
        auto* d_f32_mse = static_cast<float*>(arena.alloc(h_w.size() * sizeof(float), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_w16, d_d46, d_g46, d_r46, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_w16, d_dmse, d_gmse, d_rmse, R, C, err), err.c_str());

        ops::Q6Matrix m46{};
        m46.blocks = d_d46; m46.nvfp4_gscales = d_g46; m46.row_scales = d_r46; m46.rows = R; m46.cols = C;
        ops::Q6Matrix mmse{};
        mmse.blocks = d_dmse; mmse.nvfp4_gscales = d_gmse; mmse.row_scales = d_rmse; mmse.rows = R; mmse.cols = C;
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(m46, d_f32_46, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mmse, d_f32_mse, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint8_t> h_gs(static_cast<size_t>(R) * (C >> 4));
        std::vector<float> h_46(h_w.size()), h_mse(h_w.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gs.data(), d_gmse, h_gs.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_46.data(), d_f32_46, h_46.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mse.data(), d_f32_mse, h_mse.size() * sizeof(float), err), err.c_str());
        for (uint8_t b : h_gs) {
            EXTENSA_ASSERT_MSG((b & 0x7Fu) != 0x7Fu, "NVFP4 MSE packer emitted E4M3 NaN scale");
        }
        const double r46 = rel_l2(h_46, h_w);
        const double rmse = rel_l2(h_mse, h_w);
        std::printf("[PASS] phase14a_nvfp4_mse_packer (4/6_rel=%.5f -> mse_rel=%.5f)\n", r46, rmse);
        EXTENSA_ASSERT_MSG(rmse <= r46 + 1e-6, "NVFP4 MSE packer should beat or match Four-over-Six");
        EXTENSA_ASSERT_MSG(rmse < 0.12, "NVFP4 MSE packer relative error too high");
    }

    // 2. Fused Shared-Expert NVFP4 (B = 1, 2, 4, 8, 9) + apply_sigmoid_gate + MXFP8 dispatch + FP8 prefill dequant
    {
        arena.reset();
        constexpr uint32_t H = 2048u, INTER = 512u, MAX_B = 9u;
        std::vector<float> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H), h_x(MAX_B * H);
        fill_det(h_g, 1411u, 0.15f);
        fill_det(h_u, 1412u, 0.15f);
        fill_det(h_d, 1413u, 0.15f);
        fill_det(h_eg, 1414u, 0.15f);
        fill_det(h_x, 1415u, 0.50f);
        auto h_g16 = to_bf16_vec(h_g);
        auto h_u16 = to_bf16_vec(h_u);
        auto h_d16 = to_bf16_vec(h_d);
        auto h_eg16 = to_bf16_vec(h_eg);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(H) * INTER * 2u, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2u, 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(MAX_B * H * 2u, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(MAX_B * INTER * 2u, 256));
        auto* d_out = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_out_gated = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_gs_out = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));

        auto alloc_mxfp8_nvfp4 = [&](const std::vector<uint16_t>& w16, uint32_t r, uint32_t c) {
            ops::MxFp8Matrix m{};
            m.rows = r; m.cols = c;
            m.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(r) * (c >> 1), 256));
            m.scales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(r) * (c >> 4), 256));
            m.nvfp4_rscales = static_cast<float*>(arena.alloc(r * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, w16.data(), w16.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, m.data, m.scales, m.nvfp4_rscales, r, c, err), err.c_str());
            return m;
        };
        ops::MxFp8Matrix mg = alloc_mxfp8_nvfp4(h_g16, INTER, H);
        ops::MxFp8Matrix mu = alloc_mxfp8_nvfp4(h_u16, INTER, H);
        ops::MxFp8Matrix md = alloc_mxfp8_nvfp4(h_d16, H, INTER);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg16.data(), h_eg16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

        // Dequant exact NVFP4 weights to FP32 on GPU to build exact quantized reference on CPU.
        auto* d_wg_f32 = static_cast<float*>(arena.alloc(INTER * H * sizeof(float), 256));
        auto* d_wu_f32 = static_cast<float*>(arena.alloc(INTER * H * sizeof(float), 256));
        auto* d_wd_f32 = static_cast<float*>(arena.alloc(H * INTER * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(mg, d_wg_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(mu, d_wu_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_f32(md, d_wd_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wg_q(INTER * H), wu_q(INTER * H), wd_q(H * INTER);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wg_q.data(), d_wg_f32, wg_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wu_q.data(), d_wu_f32, wu_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wd_q.data(), d_wd_f32, wd_q.size() * sizeof(float), err), err.c_str());

        std::vector<float> ref_out(MAX_B * H, 0.0f), ref_gated(MAX_B * H, 0.0f), ref_gs(MAX_B, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            float gs = 0.0f;
            for (uint32_t k = 0; k < H; ++k) {
                uint32_t bits = static_cast<uint32_t>(h_eg16[k]) << 16;
                float egf = 0.0f; std::memcpy(&egf, &bits, 4);
                gs += egf * h_x[b * H + k];
            }
            ref_gs[b] = gs;
            const float sig_g = 1.0f / (1.0f + std::exp(-gs));
            std::vector<float> inter(INTER, 0.0f);
            for (uint32_t r = 0; r < INTER; ++r) {
                float gv = 0.0f, uv = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    gv += wg_q[r * H + k] * h_x[b * H + k];
                    uv += wu_q[r * H + k] * h_x[b * H + k];
                }
                inter[r] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            for (uint32_t r = 0; r < H; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < INTER; ++k) acc += wd_q[r * INTER + k] * inter[k];
                ref_out[b * H + r] = acc;
                ref_gated[b * H + r] = acc * sig_g;
            }
        }

        double max_rel_ungated = 0.0, max_rel_gated = 0.0;
        for (uint32_t B : {1u, 2u, 4u, 8u, 9u}) {
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mg, mu, md, d_eg, d_x, d_xf16, d_if16, d_out, d_gs_out, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(
                mg.as_nvfp4(), mu.as_nvfp4(), md.as_nvfp4(), d_eg, d_x, d_xf16, d_if16, d_out_gated, d_gs_out,
                B, nullptr, err, /*apply_sigmoid_gate=*/true), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> got_u(B * H), got_g(B * H), got_gs(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_u.data(), d_out, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_g.data(), d_out_gated, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_gs.data(), d_gs_out, B * sizeof(float), err), err.c_str());

            std::vector<float> ru(ref_out.begin(), ref_out.begin() + B * H);
            std::vector<float> rg(ref_gated.begin(), ref_gated.begin() + B * H);
            const double rel_u = rel_l2(got_u, ru);
            const double rel_g = rel_l2(got_g, rg);
            max_rel_ungated = std::max(max_rel_ungated, rel_u);
            max_rel_gated = std::max(max_rel_gated, rel_g);
            EXTENSA_ASSERT_MSG(rel_u < 3e-3, "shared_expert NVFP4 ungated parity failed");
            EXTENSA_ASSERT_MSG(rel_g < 3e-3, "shared_expert NVFP4 gated parity failed");
            for (uint32_t b = 0; b < B; ++b) {
                EXTENSA_ASSERT_MSG(std::fabs(got_gs[b] - ref_gs[b]) < 2e-3f, "shared_expert gate_scalar mismatch");
            }
        }

        // Also test prefill dequant_mxfp8_to_fp8 + gemm_fp8_raw on NVFP4-backed MxFp8Matrix
        auto* d_wfp8 = static_cast<uint8_t*>(arena.alloc(INTER * H, 256));
        auto* d_wsc = static_cast<float*>(arena.alloc(INTER * sizeof(float), 256));
        auto* d_xfp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * H, 256));
        auto* d_xsc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
        auto* d_yfp8 = static_cast<float*>(arena.alloc(MAX_B * INTER * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_fp8(mg, d_wfp8, d_wsc, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, MAX_B, H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_wfp8, d_wsc, d_xfp8, d_xsc, d_yfp8, MAX_B, INTER, H, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_pf(MAX_B * INTER), ref_pf(MAX_B * INTER, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_pf.data(), d_yfp8, got_pf.size() * sizeof(float), err), err.c_str());
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < INTER; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < H; ++k) acc += wg_q[r * H + k] * h_x[b * H + k];
                ref_pf[b * INTER + r] = acc;
            }
        }
        const double rel_pf = rel_l2(got_pf, ref_pf);
        EXTENSA_ASSERT_MSG(rel_pf < 0.05, "shared_expert NVFP4 FP8-TC prefill parity failed");
        std::printf("[PASS] phase14a_shared_expert_nvfp4 (B=1..9, ungated_rel=%.5f, gated_rel=%.5f, fp8_prefill_rel=%.5f)\n",
                    max_rel_ungated, max_rel_gated, rel_pf);
    }

    // 3. QSA NVFP4 (Q6Matrix with nvfp4_gscales: gemv_q6, gemv_q6_batch B=1..9, dequant_q6_to_fp8 + kQ6Fp8Alpha)
    //    sm_61: resolve_dense_nvfp4_policy() never enables QSA NVFP4 below compute capability 7.0, so this layout and its
    //    FP8-TC prefill contract are skipped there. gemv_q6_batch on it reaches gemv_nvfp4_batch -> the sm_61 dp4a kernel
    //    that the DFlash2 drafter does use on sm_61; that kernel quantizes x to int8 per 32 columns (amax / 127), which
    //    alone costs about 4.6e-3 relative L2 on this input, above the 3e-3 bound meant for f32/f16 activations. On
    //    sm_61 its B > 1 results are checked against a reference with the same int8 activation quantization instead.
    {
        arena.reset();
        const bool sm61 = blas.is_sm61();
        constexpr uint32_t R = 640u, C = 2048u, MAX_B = 9u;
        std::vector<float> h_w(R * C), h_x(MAX_B * C);
        fill_det(h_w, 1421u, 0.20f);
        fill_det(h_x, 1422u, 0.40f);
        auto h_w16 = to_bf16_vec(h_w);

        auto* d_w16 = static_cast<uint16_t*>(arena.alloc(h_w16.size() * 2u, 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * C * sizeof(float), 256));
        auto* d_y = static_cast<float*>(arena.alloc(MAX_B * R * sizeof(float), 256));
        ops::Q6Matrix mq{};
        mq.rows = R; mq.cols = C;
        mq.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 1), 256));
        mq.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(R) * (C >> 4), 256));
        mq.row_scales = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_w16, mq.blocks, mq.nvfp4_gscales, mq.row_scales, R, C, err), err.c_str());

        auto* d_wq = static_cast<float*>(arena.alloc(R * C * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mq, d_wq, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wq(R * C);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wq.data(), d_wq, wq.size() * sizeof(float), err), err.c_str());
        std::vector<float> ref_y(MAX_B * R, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < C; ++k) acc += wq[r * C + k] * h_x[b * C + k];
                ref_y[b * R + r] = acc;
            }
        }

        // sm_61 only: the same reference with x quantized like quantize_mixed_q8_per32_sm61_kernel.
        std::vector<float> ref_y_q8;
        if (sm61) {
            ref_y_q8.assign(MAX_B * R, 0.0f);
            std::vector<double> xq(C);
            for (uint32_t b = 0; b < MAX_B; ++b) {
                for (uint32_t g = 0; g < C / 32u; ++g) {
                    float am = 0.0f;
                    for (uint32_t t = 0; t < 32u; ++t) am = std::max(am, std::fabs(h_x[b * C + g * 32u + t]));
                    const bool nz = am > 1e-30f;
                    const float inv = nz ? (127.0f / am) : 0.0f;
                    const double sc = nz ? static_cast<double>(am / 127.0f) : 1.0;
                    for (uint32_t t = 0; t < 32u; ++t) {
                        const int q = static_cast<int>(std::nearbyint(h_x[b * C + g * 32u + t] * inv));
                        xq[g * 32u + t] = static_cast<double>(std::clamp(q, -127, 127)) * sc;
                    }
                }
                for (uint32_t r = 0; r < R; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < C; ++k) acc += static_cast<double>(wq[r * C + k]) * xq[k];
                    ref_y_q8[b * R + r] = static_cast<float>(acc);
                }
            }
        }

        double max_rel = 0.0, sm61_rel_q8 = 0.0, sm61_rel_f32 = 0.0;
        for (uint32_t B : {1u, 4u, 8u, 9u}) {
            if (B == 1u) {
                EXTENSA_ASSERT_MSG(ops::gemv_q6(mq, d_x, d_y, nullptr, err), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(mq, d_x, d_y, B, nullptr, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> got(B * R);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_y, B * R * sizeof(float), err), err.c_str());
            std::vector<float> rr(ref_y.begin(), ref_y.begin() + B * R);
            const double rel = rel_l2(got, rr);
            if (sm61 && B > 1u) {
                std::vector<float> rq(ref_y_q8.begin(), ref_y_q8.begin() + B * R);
                const double rel_q8 = rel_l2(got, rq);
                sm61_rel_q8 = std::max(sm61_rel_q8, rel_q8);
                sm61_rel_f32 = std::max(sm61_rel_f32, rel);
                if (!(rel_q8 < 1e-3)) {
                    std::fprintf(stderr, "sm_61 NVFP4 dp4a B=%u: rel_q8=%.6f rel_f32=%.6f\n", B, rel_q8, rel);
                }
                EXTENSA_ASSERT_MSG(rel_q8 < 1e-3, "sm_61 NVFP4 dp4a gemv_nvfp4_batch parity (int8-x reference) failed");
                continue;
            }
            max_rel = std::max(max_rel, rel);
            if (!(rel < 3e-3)) std::fprintf(stderr, "QSA NVFP4 gemv B=%u: rel=%.6f\n", B, rel);
            EXTENSA_ASSERT_MSG(rel < 3e-3, "QSA NVFP4 gemv_q6_batch parity failed");
        }

        if (sm61) {
            std::printf("[SKIP] phase14a_qsa_nvfp4 on sm_61 (QSA NVFP4 is never enabled below compute capability 7.0); "
                        "checked instead: B=1 gemv_nvfp4 rel=%.5f, B=4..9 sm_61 dp4a kernel (DFlash2 path, int8 x per 32) "
                        "rel=%.6f vs int8-x reference, %.5f vs f32-x reference\n",
                        max_rel, sm61_rel_q8, sm61_rel_f32);
        } else {
            // Verify Q6-prefill FP8-TC contract: dequant_q6_to_fp8 + gemm_fp8_raw(..., mq.row_scales, ..., kQ6Fp8Alpha)
            auto* d_wfp8 = static_cast<uint8_t*>(arena.alloc(R * C, 256));
            auto* d_xfp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * C, 256));
            auto* d_xsc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(blas.dequant_q6_to_fp8(mq, d_wfp8, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, MAX_B, C, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_wfp8, mq.row_scales, d_xfp8, d_xsc, d_y, MAX_B, R, C,
                                                 ops::BlasContext::kQ6Fp8Alpha, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> got_pf(MAX_B * R);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_pf.data(), d_y, got_pf.size() * sizeof(float), err), err.c_str());
            const double rel_pf = rel_l2(got_pf, ref_y);
            EXTENSA_ASSERT_MSG(rel_pf < 0.05, "QSA NVFP4 FP8-TC prefill contract failed");
            std::printf("[PASS] phase14a_qsa_nvfp4 (B=1..9, gemv_rel=%.5f, fp8_prefill_rel=%.5f)\n", max_rel, rel_pf);
        }
    }

    // 4. HC NVFP4 (hc_read_fused_q6_fp8_batch with NVFP4 down + up + block_inject & cached Fp8Matrix prefill)
    {
        arena.reset();
        constexpr uint32_t LO = 256u, SDIM = 8192u, H = 2048u, HC = 4u, MAX_B = 8u;
        std::vector<float> h_dn(LO * SDIM), h_up(SDIM * LO), h_inj(HC * SDIM), h_xn(MAX_B * SDIM);
        fill_det(h_dn, 1431u, 0.12f);
        fill_det(h_up, 1432u, 0.12f);
        fill_det(h_inj, 1433u, 0.12f);
        fill_det(h_xn, 1434u, 0.50f);
        auto h_dn16 = to_bf16_vec(h_dn);
        auto h_up16 = to_bf16_vec(h_up);
        auto h_inj16 = to_bf16_vec(h_inj);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(LO) * SDIM * 2u, 256));
        ops::Q6Matrix mdn{};
        mdn.rows = LO; mdn.cols = SDIM;
        mdn.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(LO) * (SDIM >> 1), 256));
        mdn.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(LO) * (SDIM >> 4), 256));
        mdn.row_scales = static_cast<float*>(arena.alloc(LO * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_dn16.data(), h_dn16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, mdn.blocks, mdn.nvfp4_gscales, mdn.row_scales, LO, SDIM, err), err.c_str());

        ops::Fp8Matrix mup{};
        mup.rows = SDIM; mup.cols = LO;
        mup.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * (LO >> 1), 256));
        mup.nvfp4_gscales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * (LO >> 4), 256));
        mup.row_scales = static_cast<float*>(arena.alloc(SDIM * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_up16.data(), h_up16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_mse(d_tmp, mup.data, mup.nvfp4_gscales, mup.row_scales, SDIM, LO, err), err.c_str());
        ops::fp8_nvfp4_register(mup);

        auto* d_inj = static_cast<uint16_t*>(arena.alloc(h_inj16.size() * 2u, 256));
        auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * sizeof(float), 256));
        auto* d_part = static_cast<float*>(arena.alloc(4u * MAX_B * LO * sizeof(float), 256));
        auto* d_mix = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_out = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj16.data(), h_inj16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

        auto* d_wdn_f32 = static_cast<float*>(arena.alloc(LO * SDIM * sizeof(float), 256));
        auto* d_wup_f32 = static_cast<float*>(arena.alloc(SDIM * LO * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_f32(mdn, d_wdn_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_f32(mup, d_wup_f32, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> wdn_q(LO * SDIM), wup_q(SDIM * LO);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wdn_q.data(), d_wdn_f32, wdn_q.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(wup_q.data(), d_wup_f32, wup_q.size() * sizeof(float), err), err.c_str());

        std::vector<float> ref_mix(MAX_B * H, 0.0f), ref_inj(MAX_B * HC, 0.0f), h_lo_silu(MAX_B * LO, 0.0f);
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < LO; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < SDIM; ++k) acc += wdn_q[r * SDIM + k] * h_xn[b * SDIM + k];
                const float v = acc * 0.25f;
                h_lo_silu[b * LO + r] = v / (1.0f + std::exp(-v));
            }
            for (uint32_t c = 0; c < HC; ++c) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < SDIM; ++k) {
                    uint32_t bits = static_cast<uint32_t>(h_inj16[c * SDIM + k]) << 16;
                    float f = 0.0f; std::memcpy(&f, &bits, 4);
                    acc += f * h_xn[b * SDIM + k];
                }
                ref_inj[b * HC + c] = acc;
            }
            for (uint32_t d = 0; d < H; ++d) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < HC; ++c) {
                    const uint32_t r = c * H + d;
                    float g = 0.0f;
                    for (uint32_t k = 0; k < LO; ++k) g += wup_q[r * LO + k] * h_lo_silu[b * LO + k];
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    sum += h_xn[b * SDIM + r] * sig;
                }
                ref_mix[b * H + d] = 0.25f * sum;
            }
        }

        double max_mix_rel = 0.0, max_inj_rel = 0.0;
        for (uint32_t B : {1u, 4u, 8u}) {
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                mdn, mup, d_xn, d_part, d_mix, B, nullptr, err, d_inj, d_inj_out), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> got_m(B * H), got_i(B * HC);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_m.data(), d_mix, B * H * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_i.data(), d_inj_out, B * HC * sizeof(float), err), err.c_str());
            std::vector<float> rm(ref_mix.begin(), ref_mix.begin() + B * H);
            std::vector<float> ri(ref_inj.begin(), ref_inj.begin() + B * HC);
            max_mix_rel = std::max(max_mix_rel, rel_l2(got_m, rm));
            max_inj_rel = std::max(max_inj_rel, rel_l2(got_i, ri));
            EXTENSA_ASSERT_MSG(max_mix_rel < 3e-3, "HC NVFP4 fused read mixed parity failed");
            EXTENSA_ASSERT_MSG(max_inj_rel < 2e-3, "HC NVFP4 fused block_inject parity failed");
        }

        // Test transparent cached NVFP4->FP8 unpack inside BlasContext::gemm_fp8_raw_to_bf16 across 2 calls (miss + hit)
        auto* d_lo_f32 = static_cast<float*>(arena.alloc(MAX_B * LO * sizeof(float), 256));
        auto* d_lo_fp8 = static_cast<uint8_t*>(arena.alloc(MAX_B * LO, 256));
        auto* d_lo_sc = static_cast<float*>(arena.alloc(MAX_B * sizeof(float), 256));
        auto* d_gate_bf16 = static_cast<uint16_t*>(arena.alloc(MAX_B * SDIM * 2u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_lo_f32, h_lo_silu.data(), h_lo_silu.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_lo_f32, d_lo_fp8, d_lo_sc, MAX_B, LO, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(mup.data, mup.row_scales, d_lo_fp8, d_lo_sc, d_gate_bf16,
                                                     4u, SDIM, LO, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(mup.data, mup.row_scales, d_lo_fp8 + 4u * LO, d_lo_sc + 4u,
                                                     d_gate_bf16 + 4u * SDIM, 4u, SDIM, LO, 1.0f, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> got_g16(MAX_B * SDIM);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_g16.data(), d_gate_bf16, got_g16.size() * 2u, err), err.c_str());
        std::vector<float> got_gf(MAX_B * SDIM), ref_gf(MAX_B * SDIM, 0.0f);
        for (size_t i = 0; i < got_g16.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(got_g16[i]) << 16;
            std::memcpy(&got_gf[i], &bits, 4);
        }
        for (uint32_t b = 0; b < MAX_B; ++b) {
            for (uint32_t r = 0; r < SDIM; ++r) {
                float g = 0.0f;
                for (uint32_t k = 0; k < LO; ++k) g += wup_q[r * LO + k] * h_lo_silu[b * LO + k];
                ref_gf[b * SDIM + r] = g;
            }
        }
        const double rel_up_pf = rel_l2(got_gf, ref_gf);
        EXTENSA_ASSERT_MSG(rel_up_pf < 0.05, "HC.up NVFP4 cached FP8-TC prefill parity failed");
        ops::fp8_nvfp4_unregister(mup.data);
        std::printf("[PASS] phase14a_hc_nvfp4 (B=1..8, mix_rel=%.5f, inj_rel=%.5f, cached_fp8_prefill_rel=%.5f)\n",
                    max_mix_rel, max_inj_rel, rel_up_pf);
    }

    // 5. MemoryPlan exact VRAM & extra hot VRAM expert slot accounting across toggles & architectures
    {
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        const auto prev_sh = save_env("EXTENSA_SHARED_NVFP4");
        const auto prev_qsa = save_env("EXTENSA_QSA_NVFP4");
        const auto prev_hc = save_env("EXTENSA_HC_NVFP4");
        const auto prev_vr = save_env("EXTENSA_VRAM_RECLAIM");

        models::qwen4_moe::Qwen4Config cfg{};
        DeviceInfo d120 = dev; d120.cc_major = 12; d120.cc_minor = 0;
        d120.vram_total_bytes = 8ull << 30; d120.vram_free_bytes = 7800ull << 20;
        DeviceInfo d89 = d120; d89.cc_major = 8; d89.cc_minor = 9;
        DeviceInfo d61 = d120; d61.cc_major = 6; d61.cc_minor = 1;

        set_env_var("EXTENSA_VRAM_RECLAIM", "0");
        set_env_var("EXTENSA_SHARED_NVFP4", nullptr);
        set_env_var("EXTENSA_QSA_NVFP4", nullptr);
        set_env_var("EXTENSA_HC_NVFP4", nullptr);
        const auto p_def_120 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        const auto p_def_89 = models::qwen4_moe::compute_memory_plan(cfg, d89, 131072u, true, true);
        const auto p_def_61 = models::qwen4_moe::compute_memory_plan(cfg, d61, 131072u, true, true);
        const auto p_bf16 = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, false, true);
        EXTENSA_ASSERT(p_def_120.nvfp4_policy.shared_nvfp4 && !p_def_120.nvfp4_policy.qsa_nvfp4 && !p_def_120.nvfp4_policy.hc_nvfp4);
        EXTENSA_ASSERT(p_def_89.nvfp4_policy.shared_nvfp4 && !p_def_89.nvfp4_policy.qsa_nvfp4 && !p_def_89.nvfp4_policy.hc_nvfp4);
        EXTENSA_ASSERT(!p_def_61.nvfp4_policy.any());
        EXTENSA_ASSERT(!p_bf16.nvfp4_policy.any());

        set_env_var("EXTENSA_SHARED_NVFP4", "0");
        const auto p_base = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        set_env_var("EXTENSA_SHARED_NVFP4", "1");
        set_env_var("EXTENSA_QSA_NVFP4", "1");
        const auto p_sh_qsa = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);
        set_env_var("EXTENSA_HC_NVFP4", "1");
        const auto p_all = models::qwen4_moe::compute_memory_plan(cfg, d120, 131072u, true, true);

        set_env_var("EXTENSA_SHARED_NVFP4", prev_sh.first ? prev_sh.second.c_str() : nullptr);
        set_env_var("EXTENSA_QSA_NVFP4", prev_qsa.first ? prev_qsa.second.c_str() : nullptr);
        set_env_var("EXTENSA_HC_NVFP4", prev_hc.first ? prev_hc.second.c_str() : nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM", prev_vr.first ? prev_vr.second.c_str() : nullptr);

        EXTENSA_ASSERT(p_def_120.expert_cache_slots >= p_base.expert_cache_slots + 32u);
        EXTENSA_ASSERT(p_sh_qsa.expert_cache_slots >= p_base.expert_cache_slots + 67u);
        EXTENSA_ASSERT(p_all.expert_cache_slots >= p_base.expert_cache_slots + 130u);
        std::printf("[PASS] phase14a_memory_plan_slots (base=%u, +sh=%u[+%u], +qsa=%u[+%u], +all=%u[+%u])\n",
                    p_base.expert_cache_slots,
                    p_def_120.expert_cache_slots, p_def_120.expert_cache_slots - p_base.expert_cache_slots,
                    p_sh_qsa.expert_cache_slots, p_sh_qsa.expert_cache_slots - p_base.expert_cache_slots,
                    p_all.expert_cache_slots, p_all.expert_cache_slots - p_base.expert_cache_slots);
    }
}

void test_v08_b3_b7_vram_cache_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;
    std::string err;

    // 1. Pure-CPU B7 cache policy v2 unit tests (sublinear LRFU, tightened reuse filter, 4-round lock,
    //    PCIe burst calibration, smooth exp_mult, online GPU-arm EMA, parse_cpu_list_string hardening)
    {
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(0u) - 0.0f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(1u) - 1.0f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(2u) - 1.15f) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(lrfu_sublinear_weight(8u) - 2.05f) < 1e-5f);

        // Tightened reuse filter: cnt=2 single-round rejected, cnt=3 single-round accepted,
        // cross-round steps_since in [1..32] accepted, 33 rejected.
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(10.0f, 1.0f, 2u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(10.0f, 1.0f, 3u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(1.20f, 1.0f, 1u, 32u, false));
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(10.0f, 1.0f, 1u, 33u, false));
        EXTENSA_ASSERT(!should_admit_expert_swap_v2(1.10f, 1.0f, 3u, 5u, false));
        EXTENSA_ASSERT(should_admit_expert_swap_v2(1.08f, 1.0f, 3u, 5u, true));

        // Anti-thrashing 4-round victim lock
        EXTENSA_ASSERT(!is_victim_slot_locked(0u, 10u, 4u));
        EXTENSA_ASSERT(is_victim_slot_locked(10u, 10u, 4u));
        EXTENSA_ASSERT(is_victim_slot_locked(10u, 14u, 4u));
        EXTENSA_ASSERT(!is_victim_slot_locked(10u, 15u, 4u));

        // PCIe-BW-calibrated base_burst & smooth exp_mult & online GPU-arm EMA
        EXTENSA_ASSERT(calibrate_pcie_base_burst(5, 8) == 24u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(4, 16) == 24u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(4, 8) == 18u);
        EXTENSA_ASSERT(calibrate_pcie_base_burst(3, 8) == 12u);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(0.10, 0.20) - 1.0) < 1e-9);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(0.40, 0.20) - 1.40) < 1e-9);
        EXTENSA_ASSERT(std::fabs(compute_exp_mult_v2(2.00, 0.20) - 1.80) < 1e-9);

        double b_ms = 0.025, ph_ms = 0.0065;
        for (int i = 0; i < 40; ++i) {
            update_gpu_arm_ema(b_ms, ph_ms, 10u, 0.030 + 0.015 * 10.0);
        }
        EXTENSA_ASSERT(ph_ms > 0.012 && ph_ms < 0.018);

        // P1 #15 parse_cpu_list_string hardening (no uncaught exception on huge values, cap <= 4096)
        const auto p_ok = ops::parse_cpu_list_string("0-3,8,4096");
        EXTENSA_ASSERT(p_ok.size() == 6u && p_ok.back() == 4096u);
        const auto p_bad = ops::parse_cpu_list_string("99999999999999999999999,5000,0-99999,2");
        for (uint32_t id : p_bad) EXTENSA_ASSERT(id <= 4096u);
        EXTENSA_ASSERT(std::find(p_bad.begin(), p_bad.end(), 2u) != p_bad.end());
        EXTENSA_ASSERT(std::find(p_bad.begin(), p_bad.end(), 5000u) == p_bad.end());

        // B6 MemoryPlan VRAM reclamation check (+50+ slots on 8 GB RTX 5060)
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        const auto prev_vr = save_env("EXTENSA_VRAM_RECLAIM");
        DeviceInfo d5060{};
        d5060.cc_major = 12;
        d5060.cc_minor = 0;
        d5060.vram_total_bytes = 8ull << 30;
        d5060.vram_free_bytes = 7800ull << 20;
        Qwen4Config cfg{};
        set_env_var("EXTENSA_VRAM_RECLAIM", "0");
        const auto plan_off = compute_memory_plan(cfg, d5060, 131072u, true, true);
        set_env_var("EXTENSA_VRAM_RECLAIM", "1");
        const auto plan_on = compute_memory_plan(cfg, d5060, 131072u, true, true);
        const auto prev_vrw = save_env("EXTENSA_VRAM_RECLAIM_WEIGHTS");
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", "1");
        const auto plan_on_w = compute_memory_plan(cfg, d5060, 131072u, true, true);
        set_env_var("EXTENSA_VRAM_RECLAIM_WEIGHTS", prev_vrw.first ? prev_vrw.second.c_str() : nullptr);
        set_env_var("EXTENSA_VRAM_RECLAIM", prev_vr.first ? prev_vr.second.c_str() : nullptr);
        EXTENSA_ASSERT(plan_on.expert_cache_slots >= plan_off.expert_cache_slots + 14u);
        EXTENSA_ASSERT(plan_on_w.expert_cache_slots >= plan_off.expert_cache_slots + 48u);
        std::printf("[PASS] v08_b6_b7_policy_and_reclaim_plan (reclaim_gain=+%u slots [weights=+%u], ema_ph=%.4f ms)\n",
                    plan_on.expert_cache_slots - plan_off.expert_cache_slots,
                    plan_on_w.expert_cache_slots - plan_off.expert_cache_slots, ph_ms);
    }

    // 2. B5 file-backed PinnedArena mincore + advise_willneed_if_cold + advise_dontneed test
    //    Linux only: on Windows PinnedArena::init_file_backed() always fails (--expert-store mmap is not supported there).
#if defined(_WIN32)
    std::printf("[SKIP] v08_b5_mmap_mincore_dontneed on Windows (the file-backed expert arena, --expert-store mmap, is "
                "Linux-only)\n");
#else
    {
        const fs::path tmp_path =
            fs::temp_directory_path() / ("extensa-b5-mmap-test-" + std::to_string(compat::current_pid()) + ".bin");
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            EXTENSA_ASSERT(ofs.is_open());
            std::vector<uint8_t> buf(65536u, 0x5Au);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        PinnedArena arena;
        EXTENSA_ASSERT_MSG(arena.init_file_backed(tmp_path.string(), 0ull, 65536ull, MapAdvice::Random, err), err.c_str());
        EXTENSA_ASSERT(arena.is_file_backed());
        volatile uint8_t touch = arena.host_base()[0] ^ arena.host_base()[65535];
        (void) touch;
        arena.advise_willneed_if_cold(0ull, 65536ull);
        EXTENSA_ASSERT(arena.is_range_resident(0ull, 65536ull));
        arena.advise_dontneed(0ull, 65536ull);
        arena.release();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        std::printf("[PASS] v08_b5_mmap_mincore_dontneed\n");
    }
#endif

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    std::mt19937 rng(202608u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 3. B6 Inline GDN commit conv_silu + K L2-norm recomputation parity (<= 1e-6, FP32 & FP16, linear & Branch B)
    {
        constexpr uint32_t kLayers = 2u, kW = 8u;
        constexpr uint32_t kHk = 16u, kHv = 32u, kD = 128u;
        constexpr uint32_t kKeyDim = kHk * kD;
        constexpr uint32_t kQkv = 2u * kKeyDim + kHv * kD;
        constexpr uint64_t kConvHistStride = kQkv * 3ull;
        constexpr uint64_t kStateElems = static_cast<uint64_t>(kHv) * kD * kD;
        constexpr float kEps = 1e-6f;

        std::vector<float> h_hist(kLayers * kConvHistStride);
        std::vector<float> h_conv_in(kLayers * kW * kQkv);
        std::vector<float> h_conv_w(kLayers * kQkv * 4u);
        std::vector<float> h_gate(kLayers * kW * kHv);
        std::vector<float> h_beta(kLayers * kW * kHv);
        std::vector<float> h_st0(kLayers * kStateElems);
        for (float& v : h_hist) v = nd(rng);
        for (float& v : h_conv_in) v = nd(rng);
        for (float& v : h_conv_w) v = nd(rng) * 0.25f;
        for (float& v : h_gate) v = -std::fabs(nd(rng)) * 0.5f;
        for (float& v : h_beta) v = 0.1f + 0.1f * std::fabs(nd(rng));
        for (float& v : h_st0) v = nd(rng) * 0.1f;

        auto* d_hist = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_conv_in = static_cast<float*>(arena.alloc(h_conv_in.size() * 4ull, 256));
        auto* d_conv_w = static_cast<float*>(arena.alloc(h_conv_w.size() * 4ull, 256));
        auto* d_conv_w_ptrs = static_cast<const float**>(arena.alloc(kLayers * sizeof(const float*), 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(h_conv_in.size() * 4ull, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(h_gate.size() * 4ull, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(h_beta.size() * 4ull, 256));
        auto* d_st_ref = static_cast<float*>(arena.alloc(h_st0.size() * 4ull, 256));
        auto* d_st_inl = static_cast<float*>(arena.alloc(h_st0.size() * 4ull, 256));
        auto* d_st_ref_h = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2ull, 256));
        auto* d_st_inl_h = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_in, h_conv_in.data(), h_conv_in.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * 4ull, err), err.c_str());

        const float* h_wptrs[kLayers] = {d_conv_w, d_conv_w + kQkv * 4u};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w_ptrs, h_wptrs, sizeof(h_wptrs), err), err.c_str());

        std::vector<float> h_dt(kHv, 0.0f), h_aneg(kHv, -1.0f), h_alpha(kW * kHv, 0.0f), h_beta_in(kW * kHv, 0.0f);
        auto* d_dt = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_aneg = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_alpha = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_beta_in = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_dummy_g = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        auto* d_dummy_b = static_cast<float*>(arena.alloc(kW * kHv * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt, h_dt.data(), h_dt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_aneg, h_aneg.data(), h_aneg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta_in.data(), h_beta_in.size() * 4ull, err), err.c_str());

        auto check_mode = [&](uint32_t accepted, uint32_t branch_b_start) {
            // Reference: immutable conv_silu + L2 norm into d_qkv (matching forward_chunk verify path)
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const float* in_l = d_conv_in + static_cast<size_t>(l) * kW * kQkv;
                float* qkv_l = d_qkv + static_cast<size_t>(l) * kW * kQkv;
                const float* hist_l = d_hist + static_cast<size_t>(l) * kConvHistStride;
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(
                                       const_cast<float*>(hist_l), in_l, h_wptrs[l], qkv_l,
                                       kW, kQkv, nullptr, 0, 0, nullptr, err, /*update_hist=*/false, branch_b_start),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(
                                       qkv_l, d_alpha, d_beta_in, d_dt, d_aneg, d_dummy_g, d_dummy_b,
                                       kW, kQkv, kKeyDim, kHk, kHv, kD, kEps, nullptr, err),
                                   err.c_str());
            }
            // FP32 state parity
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st0.data(), h_st0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_inl, h_st0.data(), h_st0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers(
                                   d_st_ref, kStateElems, d_qkv, d_gate, d_beta,
                                   kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, nullptr, err, branch_b_start),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_inline(
                                   d_st_inl, kStateElems, d_conv_in, d_hist, kConvHistStride, d_conv_w_ptrs,
                                   d_gate, d_beta, kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, kEps,
                                   nullptr, err, branch_b_start),
                               err.c_str());
            std::vector<float> sr(h_st0.size()), si(h_st0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sr.data(), d_st_ref, sr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(si.data(), d_st_inl, si.size() * 4ull, err), err.c_str());
            float max_f32 = 0.0f;
            for (size_t i = 0; i < sr.size(); ++i) max_f32 = std::max(max_f32, std::fabs(sr[i] - si[i]));
            EXTENSA_ASSERT(max_f32 <= 1e-6f);

            // FP16 state parity
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_st_ref_h, h_st0.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_st_inl_h, h_st0.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                                   d_st_ref_h, kStateElems, d_qkv, d_gate, d_beta,
                                   kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, nullptr, err, branch_b_start),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16_inline(
                                   d_st_inl_h, kStateElems, d_conv_in, d_hist, kConvHistStride, d_conv_w_ptrs,
                                   d_gate, d_beta, kLayers, kW, accepted, kQkv, kKeyDim, kHk, kHv, kEps,
                                   nullptr, err, branch_b_start),
                               err.c_str());
            std::vector<uint16_t> hr(h_st0.size()), hi(h_st0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_st_ref_h, hr.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_st_inl_h, hi.size() * 2ull, err), err.c_str());
            uint32_t f16_ulps = 0u;
            for (size_t i = 0; i < hr.size(); ++i) {
                const uint32_t d = (hr[i] > hi[i]) ? (hr[i] - hi[i]) : (hi[i] - hr[i]);
                if (d > f16_ulps) f16_ulps = d;
            }
            EXTENSA_ASSERT(f16_ulps <= 1u);
            return max_f32;
        };

        const float d_lin = check_mode(5u, 0u);
        const float d_brb = check_mode(4u, 4u);
        std::printf("[PASS] v08_b6_gdn_commit_inline_parity (lin=%.2e, branchB=%.2e <= 1e-6, fp16<=1ulp)\n",
                    d_lin, d_brb);
    }

    // 4. B7 GPU Q8_16 interleaved quantizer vs CPU quantize_split_q8_16_interleaved_ref bit-exact parity
    //    + FP16 H2D return combine parity (< 1e-3)
    {
        arena.reset();
        constexpr uint32_t kB = 8u, kH = 2048u, kNg = kH >> 4;
        std::vector<float> h_x(kB * kH);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng) * ((i % 37 == 0) ? 4.0f : 1.0f);
        // Include an all-zero group to test zero-amax guard
        for (uint32_t j = 0; j < 16u; ++j) h_x[32u + j] = 0.0f;

        std::vector<int8_t> c_ev(kB * kNg * 8u), c_od(kB * kNg * 8u);
        std::vector<int32_t> c_b12(kB * kNg);
        std::vector<float> c_sc(kB * kNg);
        for (uint32_t b = 0; b < kB; ++b) {
            ops::quantize_split_q8_16_interleaved_ref(
                h_x.data() + static_cast<size_t>(b) * kH, kH,
                c_ev.data() + static_cast<size_t>(b) * kNg * 8u,
                c_od.data() + static_cast<size_t>(b) * kNg * 8u,
                c_b12.data() + static_cast<size_t>(b) * kNg,
                c_sc.data() + static_cast<size_t>(b) * kNg);
        }

        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
        auto* d_ev = static_cast<int8_t*>(arena.alloc(c_ev.size(), 256));
        auto* d_od = static_cast<int8_t*>(arena.alloc(c_od.size(), 256));
        auto* d_b12 = static_cast<int32_t*>(arena.alloc(c_b12.size() * 4ull, 256));
        auto* d_sc = static_cast<float*>(arena.alloc(c_sc.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::quantize_f32_to_q8_16_interleaved(d_x, d_ev, d_od, d_b12, d_sc, kH, kB, nullptr, err),
                           err.c_str());

        std::vector<int8_t> g_ev(c_ev.size()), g_od(c_od.size());
        std::vector<int32_t> g_b12(c_b12.size());
        std::vector<float> g_sc(c_sc.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_ev.data(), d_ev, g_ev.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_od.data(), d_od, g_od.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_b12.data(), d_b12, g_b12.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_sc.data(), d_sc, g_sc.size() * 4ull, err), err.c_str());

        int max_qdiff = 0;
        for (size_t i = 0; i < c_ev.size(); ++i) {
            max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(c_ev[i]) - static_cast<int>(g_ev[i])));
            max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(c_od[i]) - static_cast<int>(g_od[i])));
        }
        float max_sdiff = 0.0f;
        int max_bdiff = 0;
        for (size_t i = 0; i < c_sc.size(); ++i) {
            max_sdiff = std::max(max_sdiff, std::fabs(c_sc[i] - g_sc[i]));
            max_bdiff = std::max(max_bdiff, std::abs(c_b12[i] - g_b12[i]));
        }
        EXTENSA_ASSERT(max_qdiff <= 1 && max_bdiff <= 12 && max_sdiff <= 1e-6f);

        // FP16 H2D return combine parity (moe_combine_post_residual_rmsnorm cpu_out_f16=true vs false)
        constexpr uint32_t kHc = 4u;
        std::vector<float> h_R(kB * kHc * kH), h_routed(kB * kH), h_shared(kB * kH), h_sg(kB), h_inj(kB * kHc),
            h_gam(kHc * kH), h_cpu_f32(kB * kH);
        for (float& v : h_R) v = nd(rng) * 0.2f;
        for (float& v : h_routed) v = nd(rng) * 0.2f;
        for (float& v : h_shared) v = nd(rng) * 0.2f;
        for (float& v : h_sg) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_gam) v = 1.0f + 0.1f * nd(rng);
        for (float& v : h_cpu_f32) v = nd(rng) * 0.2f;

        std::vector<uint16_t> h_cpu_f16(kB * kH);
        for (size_t i = 0; i < h_cpu_f32.size(); ++i) {
            const float f = h_cpu_f32[i];
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t sign = (u >> 16) & 0x8000u;
            const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t man = (u >> 13) & 0x3FFu;
            if (exp <= 0) h_cpu_f16[i] = static_cast<uint16_t>(sign);
            else if (exp >= 31) h_cpu_f16[i] = static_cast<uint16_t>(sign | 0x7BFFu);
            else h_cpu_f16[i] = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
        }

        auto* d_R1 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R2 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_xn1 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_xn2 = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_ro = static_cast<float*>(arena.alloc(h_routed.size() * 4ull, 256));
        auto* d_sh = static_cast<float*>(arena.alloc(h_shared.size() * 4ull, 256));
        auto* d_sg = static_cast<float*>(arena.alloc(h_sg.size() * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(h_inj.size() * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(h_gam.size() * 4ull, 256));
        auto* d_cf32 = static_cast<float*>(arena.alloc(h_cpu_f32.size() * 4ull, 256));
        auto* d_cf16 = static_cast<uint16_t*>(arena.alloc(h_cpu_f16.size() * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R2, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ro, h_routed.data(), h_routed.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, h_gam.data(), h_gam.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cf32, h_cpu_f32.data(), h_cpu_f32.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cf16, h_cpu_f16.data(), h_cpu_f16.size() * 2ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                               d_R1, d_ro, d_sh, d_sg, d_cf32, 0xFFu, 0xFFu, d_inj, d_gam, d_xn1,
                               kH, kHc, 1e-6f, kB, nullptr, err, /*cpu_out_f16=*/false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                               d_R2, d_ro, d_sh, d_sg, d_cf16, 0xFFu, 0xFFu, d_inj, d_gam, d_xn2,
                               kH, kHc, 1e-6f, kB, nullptr, err, /*cpu_out_f16=*/true),
                           err.c_str());

        std::vector<float> r1(h_R.size()), r2(h_R.size()), x1(h_R.size()), x2(h_R.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r1.data(), d_R1, r1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r2.data(), d_R2, r2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x1.data(), d_xn1, x1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x2.data(), d_xn2, x2.size() * 4ull, err), err.c_str());
        float max_rd = 0.0f, max_xd = 0.0f;
        for (size_t i = 0; i < r1.size(); ++i) {
            max_rd = std::max(max_rd, std::fabs(r1[i] - r2[i]));
            max_xd = std::max(max_xd, std::fabs(x1[i] - x2[i]));
        }
        EXTENSA_ASSERT(max_rd < 1e-3f && max_xd < 5e-3f);

        // End-to-end CpuNvfp4Pool::run_grouped_misses_q8_f16 (consuming GPU-quantized Q8_16, returning FP16)
        // vs legacy run_grouped_misses (CPU quantize + FP32 return) parity (< 1e-3)!
        {
            constexpr uint32_t kI = 512u;
            using S = Qwen4A3BShape;
            std::vector<uint8_t> synth_slot(S::kExpertSlotBytes, 0u);
            for (size_t i = 0; i < S::kMetaOff; ++i) {
                synth_slot[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            }
            // Populate valid finite FP8 UE4M3 scales (0x38 = 1.0) in scale regions and small meta scales
            std::memset(synth_slot.data() + S::kGateScaleOff, 0x30, S::kMoeInter * (S::kHiddenSize >> 4));
            std::memset(synth_slot.data() + S::kUpScaleOff, 0x30, S::kMoeInter * (S::kHiddenSize >> 4));
            std::memset(synth_slot.data() + S::kDownScaleOff, 0x30, S::kHiddenSize * (S::kMoeInter >> 4));
            const float meta_vals[6] = {1.0f, 0.01f, 1.0f, 0.01f, 1.0f, 0.01f};
            std::memcpy(synth_slot.data() + S::kMetaOff, meta_vals, sizeof(meta_vals));

            const uint8_t* u_slots[1] = {synth_slot.data()};
            const uint32_t u_off[1] = {0u};
            const uint32_t u_cnt[1] = {3u};
            const uint32_t p_tok[3] = {0u, 3u, 7u};
            const float p_w[3] = {0.5f, 0.3f, 0.2f};
            std::vector<float> out_ref(kB * kH, 0.0f), out_tmp(kB * kH, 0.0f);
            std::vector<uint16_t> out_f16(kB * kH, 0u);
            ops::CpuNvfp4Pool pool;
            pool.init(4u);
            pool.run_grouped_misses(u_slots, u_off, u_cnt, 1u, p_tok, p_w, h_x.data(), out_ref.data(),
                                    kB, kH, kI,
                                    S::kGateDataOff, S::kGateScaleOff,
                                    S::kUpDataOff, S::kUpScaleOff,
                                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
            pool.run_grouped_misses_q8_f16(u_slots, u_off, u_cnt, 1u, p_tok, p_w,
                                           g_ev.data(), g_od.data(), g_b12.data(), g_sc.data(),
                                           out_tmp.data(), out_f16.data(),
                                           kB, kH, kI,
                                           S::kGateDataOff, S::kGateScaleOff,
                                           S::kUpDataOff, S::kUpScaleOff,
                                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
            pool.shutdown();
            float cpu_f32_diff = 0.0f, cpu_f16_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                cpu_f32_diff = std::max(cpu_f32_diff, std::fabs(out_ref[i] - out_tmp[i]));
                // Decode IEEE-754 FP16 back to FP32
                const uint16_t h = out_f16[i];
                const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu;
                const uint32_t m = h & 0x3FFu;
                float fv = 0.0f;
                if (e > 0u && e < 31u) {
                    const uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
                    std::memcpy(&fv, &bits, 4);
                } else if (e == 0u && m != 0u) {
                    fv = std::ldexp(static_cast<float>(m), -24) * (s ? -1.0f : 1.0f);
                }
                cpu_f16_diff = std::max(cpu_f16_diff, std::fabs(out_ref[i] - fv));
            }
            EXTENSA_ASSERT(cpu_f32_diff < 1e-5f && cpu_f16_diff < 1e-3f);
            std::printf("[PASS] v08_b7_gpu_q8_16_and_f16_combine (qdiff=%d, sdiff=%.2e, f16_R=%.2e, cpu_q8_f32=%.2e, cpu_f16=%.2e)\n",
                        max_qdiff, max_sdiff, max_rd, cpu_f32_diff, cpu_f16_diff);
        }
    }

    // 5. B6 router_gate Q6_32 + hc.up Q6_256 + DFlash2 INT8 KV ring parity
    {
        arena.reset();
        // 5a. router_gate [256, 2048] Q6_32 vs BF16
        constexpr uint32_t kRR = 256u, kRC = 2048u, kB = 8u;
        std::vector<uint16_t> h_rw(kRR * kRC);
        std::vector<float> h_rx(kB * kRC);
        for (auto& v : h_rw) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_rx) v = nd(rng);
        auto* d_rw_bf16 = static_cast<uint16_t*>(arena.alloc(h_rw.size() * 2ull, 256));
        auto* d_rx = static_cast<float*>(arena.alloc(h_rx.size() * 4ull, 256));
        auto* d_ry_ref = static_cast<float*>(arena.alloc(kB * kRR * 4ull, 256));
        auto* d_ry_q6 = static_cast<float*>(arena.alloc(kB * kRR * 4ull, 256));
        ops::Q6Matrix r_q6{};
        r_q6.rows = kRR;
        r_q6.cols = kRC;
        r_q6.blocks = static_cast<uint8_t*>(arena.alloc(r_q6.data_bytes(), 256));
        r_q6.row_scales = static_cast<float*>(arena.alloc(r_q6.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw_bf16, h_rw.data(), h_rw.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rx, h_rx.data(), h_rx.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_rw_bf16, r_q6.blocks, r_q6.row_scales, kRR, kRC, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_rw_bf16, d_rx, d_ry_ref, kB, kRR, kRC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(r_q6, d_rx, d_ry_q6, kB, nullptr, err), err.c_str());
        std::vector<float> yr(kB * kRR), yq(kB * kRR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yr.data(), d_ry_ref, yr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yq.data(), d_ry_q6, yq.size() * 4ull, err), err.c_str());
        double r_se = 0.0, r_ref = 0.0;
        for (size_t i = 0; i < yr.size(); ++i) {
            const double d = static_cast<double>(yr[i] - yq[i]);
            r_se += d * d;
            r_ref += static_cast<double>(yr[i]) * static_cast<double>(yr[i]);
        }
        const double r_rel = std::sqrt(r_se / std::max(r_ref, 1e-12));
        EXTENSA_ASSERT(r_rel < 0.03);

        // 5b. hc.up [8192, 256] Q6_256 vs BF16 (gemv_fp8 + dequant_fp8_to_bf16 + hc_read_fused_q6_fp8_batch)
        constexpr uint32_t kHR = 8192u, kHC = 256u;
        std::vector<uint16_t> h_hw(kHR * kHC);
        std::vector<float> h_hx(kHC);
        for (auto& v : h_hw) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_hx) v = nd(rng);
        auto* d_hw_bf16 = static_cast<uint16_t*>(arena.alloc(h_hw.size() * 2ull, 256));
        auto* d_hx = static_cast<float*>(arena.alloc(h_hx.size() * 4ull, 256));
        auto* d_hy_ref = static_cast<float*>(arena.alloc(kHR * 4ull, 256));
        auto* d_hy_q6 = static_cast<float*>(arena.alloc(kHR * 4ull, 256));
        auto* d_hw_deq = static_cast<uint16_t*>(arena.alloc(h_hw.size() * 2ull, 256));
        ops::Fp8Matrix h_q6{};
        h_q6.rows = kHR;
        h_q6.cols = kHC;
        h_q6.q6_256 = true;
        EXTENSA_ASSERT(h_q6.q6_256_data_bytes() == static_cast<uint64_t>(kHR) * 200ull);
        h_q6.data = static_cast<uint8_t*>(arena.alloc(h_q6.q6_256_data_bytes(), 256));
        h_q6.row_scales = static_cast<float*>(arena.alloc(h_q6.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hw_bf16, h_hw.data(), h_hw.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hx, h_hx.data(), h_hx.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_256(d_hw_bf16, h_q6.data, h_q6.row_scales, kHR, kHC, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16(d_hw_bf16, d_hx, d_hy_ref, kHR, kHC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8(h_q6, d_hx, d_hy_q6, nullptr, err), err.c_str());
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(h_q6, d_hw_deq, nullptr, err), err.c_str());
        blas.release();
        std::vector<float> hyr(kHR), hyq(kHR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hyr.data(), d_hy_ref, hyr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hyq.data(), d_hy_q6, hyq.size() * 4ull, err), err.c_str());
        double h_se = 0.0, h_ref = 0.0;
        for (size_t i = 0; i < kHR; ++i) {
            const double d = static_cast<double>(hyr[i] - hyq[i]);
            h_se += d * d;
            h_ref += static_cast<double>(hyr[i]) * static_cast<double>(hyr[i]);
        }
        const double h_rel = std::sqrt(h_se / std::max(h_ref, 1e-12));
        EXTENSA_ASSERT(h_rel < 0.03);

        // 5c. DFlash2 INT8 KV ring vs BF16 KV ring parity (qk_rope_ring_write + sliding_window_gqa)
        constexpr uint32_t dT = 8u, dn_q = 16u, dn_kv = 4u, dhd = 128u, dring = 256u;
        std::vector<float> hd_q(dT * dn_q * dhd), hd_k(dT * dn_kv * dhd), hd_v(dT * dn_kv * dhd), hd_gam(dhd, 1.0f);
        for (float& v : hd_q) v = nd(rng);
        for (float& v : hd_k) v = nd(rng);
        for (float& v : hd_v) v = nd(rng);
        auto* dd_q1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_q2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_k = static_cast<float*>(arena.alloc(hd_k.size() * 4ull, 256));
        auto* dd_v = static_cast<float*>(arena.alloc(hd_v.size() * 4ull, 256));
        auto* dd_gam = static_cast<float*>(arena.alloc(hd_gam.size() * 4ull, 256));
        auto* dd_rk_bf16 = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * dhd * 2ull, 256));
        auto* dd_rv_bf16 = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * dhd * 2ull, 256));
        auto* dd_rk_i8 = static_cast<int8_t*>(arena.alloc(dring * dn_kv * dhd, 256));
        auto* dd_rv_i8 = static_cast<int8_t*>(arena.alloc(dring * dn_kv * dhd, 256));
        auto* dd_rk_sc = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * 2ull, 256));
        auto* dd_rv_sc = static_cast<uint16_t*>(arena.alloc(dring * dn_kv * 2ull, 256));
        auto* dd_o_bf16 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_o_i8 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q1, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q2, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_k, hd_k.data(), hd_k.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_v, hd_v.data(), hd_v.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_gam, hd_gam.data(), hd_gam.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_bf16, dring * dn_kv * dhd * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_bf16, dring * dn_kv * dhd * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_i8, dring * dn_kv * dhd, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_i8, dring * dn_kv * dhd, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rk_sc, dring * dn_kv * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(dd_rv_sc, dring * dn_kv * 2ull, err), err.c_str());

        auto* dd_q_out1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_q_out2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                               dd_q1, dd_k, dd_v, dd_gam, dd_gam, dd_q_out1, dd_rk_bf16, dd_rv_bf16,
                               dT, 0, dring, dn_q, dn_kv, dhd, 1e-6f, 1000000.0, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                               dd_q2, dd_k, dd_v, dd_gam, dd_gam, dd_q_out2,
                               reinterpret_cast<uint16_t*>(dd_rk_i8), reinterpret_cast<uint16_t*>(dd_rv_i8),
                               dT, 0, dring, dn_q, dn_kv, dhd, 1e-6f, 1000000.0, nullptr, err,
                               nullptr, 0u, dd_rk_sc, dd_rv_sc),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(
                               dd_q_out1, dd_rk_bf16, dd_rv_bf16, dd_o_bf16,
                               dT, 0, 256u, dring, true, dn_q, dn_kv, dhd, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(
                               dd_q_out2,
                               reinterpret_cast<const uint16_t*>(dd_rk_i8), reinterpret_cast<const uint16_t*>(dd_rv_i8),
                               dd_o_i8, dT, 0, 256u, dring, true, dn_q, dn_kv, dhd, nullptr, err,
                               nullptr, nullptr, 0u, dd_rk_sc, dd_rv_sc),
                           err.c_str());
        std::vector<float> ob(hd_q.size()), oi(hd_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ob.data(), dd_o_bf16, ob.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi.data(), dd_o_i8, oi.size() * 4ull, err), err.c_str());
        double kv_se = 0.0, kv_ref = 0.0;
        for (size_t i = 0; i < ob.size(); ++i) {
            const double d = static_cast<double>(ob[i] - oi[i]);
            kv_se += d * d;
            kv_ref += static_cast<double>(ob[i]) * static_cast<double>(ob[i]);
        }
        const double kv_rel = std::sqrt(kv_se / std::max(kv_ref, 1e-12));
        EXTENSA_ASSERT(kv_rel < 0.02);
        std::printf("[PASS] v08_b6_router_q6_hcup_q6_256_df2_i8kv (router=%.4f, hc_up=%.4f, df2_i8kv=%.4f)\n",
                    r_rel, h_rel, kv_rel);
    }
}

// EXTENSA_TAIL_GRAPH pattern: one exec shared by several "layers", each captured and moved to the new parameters
// with cudaGraphExecUpdate (different buffers, gammas, masks and batch sizes), against the same launches run eagerly.
// Outputs must be byte-identical (routed-sum flush + fused combine, the MoE tail's kernels).
void test_tail_graph_exec_update_memcmp() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    constexpr uint32_t kH = 2048u, kHc = 4u, kL = 4u, kBmax = 8u;
    const uint32_t batch[kL] = {8u, 3u, 5u, 8u};
    const uint32_t gmask[kL] = {0xFFu, 0x5u, 0x1Fu, 0xF0u};
    const uint32_t cmask[kL] = {0x0Fu, 0x0u, 0x16u, 0xFFu};
    const size_t nR = static_cast<size_t>(kBmax) * kHc * kH, nB = static_cast<size_t>(kBmax) * kH;
    // per layer: R, xn (both arms), block_out (both arms), acc (both arms), shared, gate, inject, gamma, cpu f32
    const size_t per = (2 * nR + 2 * nR + 2 * nB) * 4 + 2 * nB * 8 + (nB + kBmax + kBmax * kHc + kHc * kH + nB) * 4 + 8192;
    void* scratch = nullptr;
    EXTENSA_ASSERT_MSG(cuda_malloc_dev(&scratch, per * kL, err), err.c_str());
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    uint32_t seed = 12345u;
    auto rnd = [&](float sc) {
        seed = seed * 1664525u + 1013904223u;
        return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * sc;
    };
    struct Lay {
        float *R[2], *xn[2], *bo[2], *sh, *sg, *inj, *gam, *cpu;
        unsigned long long* acc[2];
    } lay[kL];
    auto* base = static_cast<uint8_t*>(scratch);
    for (uint32_t l = 0; l < kL; ++l) {
        uint8_t* p = base + per * l;
        auto take = [&](size_t bytes) { uint8_t* q = p; p += (bytes + 255u) & ~static_cast<size_t>(255u); return q; };
        Lay& y = lay[l];
        std::vector<float> hR(nR), hB(nB), hsh(nB), hsg(kBmax), hinj(kBmax * kHc), hg(kHc * kH), hc(nB);
        std::vector<unsigned long long> hacc(nB);
        for (float& v : hR) v = rnd(0.2f);
        for (float& v : hB) v = rnd(0.2f);
        for (float& v : hsh) v = rnd(0.2f);
        for (float& v : hsg) v = rnd(1.0f);
        for (float& v : hinj) v = rnd(1.0f);
        for (float& v : hg) v = 1.0f + rnd(0.1f);
        for (float& v : hc) v = rnd(0.2f);
        for (auto& v : hacc) v = static_cast<unsigned long long>(static_cast<long long>(rnd(1.0f) * 6.8719476736e10f));
        for (int a = 0; a < 2; ++a) {
            y.R[a] = reinterpret_cast<float*>(take(nR * 4));
            y.xn[a] = reinterpret_cast<float*>(take(nR * 4));
            y.bo[a] = reinterpret_cast<float*>(take(nB * 4));
            y.acc[a] = reinterpret_cast<unsigned long long*>(take(nB * 8));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.R[a], hR.data(), nR * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(y.xn[a], nR * 4, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.bo[a], hB.data(), nB * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.acc[a], hacc.data(), nB * 8, err), err.c_str());
        }
        y.sh = reinterpret_cast<float*>(take(nB * 4));
        y.sg = reinterpret_cast<float*>(take(kBmax * 4));
        y.inj = reinterpret_cast<float*>(take(kBmax * kHc * 4));
        y.gam = reinterpret_cast<float*>(take(kHc * kH * 4));
        y.cpu = reinterpret_cast<float*>(take(nB * 4));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.sh, hsh.data(), nB * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.sg, hsg.data(), kBmax * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.inj, hinj.data(), kBmax * kHc * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.gam, hg.data(), kHc * kH * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(y.cpu, hc.data(), nB * 4, err), err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    auto tail = [&](uint32_t l, int a) -> bool {
        const Lay& y = lay[l];
        const uint32_t B = batch[l];
        if (!ops::moe_det_flush(y.acc[a], y.bo[a], B * kH, stream, err)) return false;
        return dflash2_kernels::moe_combine_post_residual_rmsnorm(
            y.R[a], y.bo[a], y.sh, y.sg, cmask[l] ? static_cast<const void*>(y.cpu) : nullptr, gmask[l], cmask[l], y.inj,
            (l & 1u) ? nullptr : y.gam, (l & 1u) ? nullptr : y.xn[a], kH, kHc, 1e-6f, B, stream, err, false);
    };
    for (uint32_t l = 0; l < kL; ++l) EXTENSA_ASSERT_MSG(tail(l, 0), err.c_str());  // eager reference
    void* exec = nullptr;
    uint32_t updated = 0u;
    for (uint32_t l = 0; l < kL; ++l) {  // captured, one shared exec
        void* g = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(tail(l, 1), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_graph(stream, g, err), err.c_str());
        if (exec != nullptr && cuda_graph_exec_update(exec, g)) {
            ++updated;
        } else {
            if (exec != nullptr) {
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                cuda_graph_exec_destroy(exec);
            }
            EXTENSA_ASSERT_MSG(cuda_graph_instantiate(g, exec, err), err.c_str());
        }
        cuda_graph_destroy(g);
        EXTENSA_ASSERT_MSG(cuda_graph_launch(exec, stream, err), err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    size_t words = 0;
    for (uint32_t l = 0; l < kL; ++l) {
        std::vector<uint8_t> a0(nR * 4), a1(nR * 4);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a0.data(), lay[l].R[0], nR * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), lay[l].R[1], nR * 4, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(a0.data(), a1.data(), nR * 4) == 0);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a0.data(), lay[l].xn[0], nR * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), lay[l].xn[1], nR * 4, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(a0.data(), a1.data(), nR * 4) == 0);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a0.data(), lay[l].bo[0], nB * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), lay[l].bo[1], nB * 4, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(a0.data(), a1.data(), nB * 4) == 0);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a0.data(), lay[l].acc[0], nB * 8, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), lay[l].acc[1], nB * 8, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(a0.data(), a1.data(), nB * 8) == 0);
        words += (2 * nR + nB + 2 * nB) ;
    }
    cuda_graph_exec_destroy(exec);
    cuda_stream_destroy(stream);
    std::printf("[PASS] tail graph exec-update vs eager memcmp (%u layers, %u updates, %zu words identical)\n", kL, updated,
                words);
}

void test_blackwell_graph_d3_d5_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    auto fill_det = [](std::vector<float>& v, uint32_t seed, float scale) {
        uint32_t s = seed;
        for (size_t i = 0; i < v.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = u * scale;
        }
    };
    auto to_bf16_vec = [](const std::vector<float>& f) {
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16(f[i]);
        return out;
    };

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // =========================================================================
    // 1. D5a: Wave-Matched 1-Launch Fused Decode HC (FP8-TC + PDL + Barrier)
    //    vs existing 2-launch hc_down + hc_up across B in {1, 4, 8}
    // =========================================================================
    {
        constexpr uint32_t H = 2048u, HC = 4u, SDIM = H * HC, LO = 256u, MAX_B = 8u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        std::vector<float> h_dn(LO * SDIM), h_up(SDIM * LO), h_inj(HC * SDIM), h_xn(MAX_B * SDIM);
        fill_det(h_dn, 5011u, 0.10f);
        fill_det(h_up, 5012u, 0.12f);
        fill_det(h_inj, 5013u, 0.10f);
        fill_det(h_xn, 5014u, 0.50f);
        auto h_dn16 = to_bf16_vec(h_dn);
        auto h_up16 = to_bf16_vec(h_up);
        auto h_inj16 = to_bf16_vec(h_inj);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(LO) * SDIM * 2u, 256));
        ops::Q6Matrix mdn{};
        mdn.rows = LO;
        mdn.cols = SDIM;
        mdn.blocks = static_cast<uint8_t*>(arena.alloc(mdn.data_bytes(), 256));
        mdn.row_scales = static_cast<float*>(arena.alloc(mdn.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_dn16.data(), h_dn16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_tmp, mdn.blocks, mdn.row_scales, LO, SDIM, err), err.c_str());

        ops::Fp8Matrix mup{};
        mup.rows = SDIM;
        mup.cols = LO;
        mup.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(SDIM) * LO, 256));
        mup.row_scales = static_cast<float*>(arena.alloc(SDIM * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_up16.data(), h_up16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mup.data, mup.row_scales, SDIM, LO, err), err.c_str());

        auto* d_inj = static_cast<uint16_t*>(arena.alloc(h_inj16.size() * 2u, 256));
        auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * sizeof(float), 256));
        auto* d_part = static_cast<float*>(arena.alloc(4u * MAX_B * LO * sizeof(float), 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_ref = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        auto* d_mix_1l = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_inj_1l = static_cast<float*>(arena.alloc(MAX_B * HC * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj16.data(), h_inj16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

        float worst_mix_abs = 0.0f;
        float worst_inj_abs = 0.0f;
        for (bool with_inj : {true, false}) {
            for (uint32_t B : {1u, 4u, 8u}) {
                ops::hc_1launch_set_override(0);
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                    mdn, mup, d_xn, d_part, d_mix_ref, B, stream, err,
                    with_inj ? d_inj : nullptr, with_inj ? d_inj_ref : nullptr), err.c_str());
                ops::hc_1launch_set_override(1);
                // Run 5 consecutive launches back-to-back to stress the self-resetting grid arrival barrier!
                for (int rep = 0; rep < 5; ++rep) {
                    EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                        mdn, mup, d_xn, d_part, d_mix_1l, B, stream, err,
                        with_inj ? d_inj : nullptr, with_inj ? d_inj_1l : nullptr), err.c_str());
                }
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> ref_m(B * H), got_m(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_m.data(), d_mix_ref, B * H * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_m.data(), d_mix_1l, B * H * sizeof(float), err), err.c_str());
                for (uint32_t b = 0; b < B; ++b) {
                    int arg_ref = 0, arg_got = 0;
                    for (uint32_t d = 0; d < H; ++d) {
                        const float rv = ref_m[b * H + d];
                        const float gv = got_m[b * H + d];
                        EXTENSA_ASSERT(std::isfinite(gv));
                        worst_mix_abs = std::max(worst_mix_abs, std::fabs(rv - gv));
                        if (rv > ref_m[b * H + arg_ref]) arg_ref = static_cast<int>(d);
                        if (gv > got_m[b * H + arg_got]) arg_got = static_cast<int>(d);
                    }
                    EXTENSA_ASSERT_MSG(arg_ref == arg_got, "D5a hc_fused_1launch argmax mismatch vs 2-launch");
                }
                if (with_inj) {
                    std::vector<float> ref_i(B * HC), got_i(B * HC);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_i.data(), d_inj_ref, B * HC * sizeof(float), err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_i.data(), d_inj_1l, B * HC * sizeof(float), err), err.c_str());
                    for (size_t i = 0; i < ref_i.size(); ++i) {
                        worst_inj_abs = std::max(worst_inj_abs, std::fabs(ref_i[i] - got_i[i]));
                    }
                }
            }
        }
        ops::hc_1launch_set_override(-1);
        EXTENSA_ASSERT_MSG(worst_mix_abs < 1e-3f, "D5a hc_fused_1launch max_abs_err exceeded 1e-3");
        EXTENSA_ASSERT_MSG(worst_inj_abs < 1e-4f, "D5a hc_fused_1launch inject max_abs_err exceeded 1e-4");
        std::printf("[PASS] d5a_hc_fused_1launch_parity (B in {1,4,8}, 5x barrier stress, mix_max_abs=%.3e, inj_max_abs=%.3e, argmax exact)\n",
                    worst_mix_abs, worst_inj_abs);
    }

    // =========================================================================
    // 2. D5b: Exact ||r||_2 Cauchy-Schwarz 3-Bit (hi3+gs/lo3) Bit-Exact Screened lm_head
    //    vs full Q6_32 across B in {1, 8} on peaked, flat, near-tie, and adversarial regimes
    // =========================================================================
    if (dev.cc_major >= 7) {
        constexpr uint32_t R = 4096u, C = 2048u, MAX_B = 8u, K = 64u;
        ops::Q6Matrix w{};
        w.rows = R;
        w.cols = C;
        const uint64_t scr_bytes = ops::gemv_q6_lmhead_screen_scratch_bytes(R, C, MAX_B, K);
        const uint64_t full_topk_ws = std::max<uint64_t>(
            scr_bytes,
            static_cast<uint64_t>(104u) * MAX_B * K * sizeof(uint64_t) + 65536u);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(align_up(static_cast<uint64_t>(R) * C * 2u + w.data_bytes() +
                                               w.row_scale_bytes() + full_topk_ws + (8ull << 20), 256u), err),
                           err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(R) * C * 2u, 256));
        w.blocks = static_cast<uint8_t*>(arena.alloc(w.data_bytes(), 256));
        w.row_scales = static_cast<float*>(arena.alloc(w.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * C * sizeof(float), 256));
        void* d_ws = arena.alloc(full_topk_ws, 256);
        auto* d_arg_ref = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));
        auto* d_arg_got = static_cast<int32_t*>(arena.alloc(MAX_B * sizeof(int32_t), 256));
        auto* d_tk_id_ref = static_cast<int32_t*>(arena.alloc(MAX_B * K * sizeof(int32_t), 256));
        auto* d_tk_val_ref = static_cast<float*>(arena.alloc(MAX_B * K * sizeof(float), 256));
        auto* d_tk_id_got = static_cast<int32_t*>(arena.alloc(MAX_B * K * sizeof(int32_t), 256));
        auto* d_tk_val_got = static_cast<float*>(arena.alloc(MAX_B * K * sizeof(float), 256));
        auto* d_surv = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

        std::vector<float> h_w(static_cast<size_t>(R) * C);
        std::vector<float> h_x(MAX_B * C);
        fill_det(h_w, 6011u, 0.08f);
        fill_det(h_x, 6012u, 0.45f);

        // Regime 0 (peaked): make row 3991 strongly aligned with x[0], and top-64 nicely stepped
        for (uint32_t c = 0; c < C; ++c) h_w[3991ull * C + c] = 0.60f * h_x[0 * C + c];
        for (uint32_t k = 1; k < 64u; ++k) {
            const uint32_t row = 100u + k * 13u;
            const float gain = 0.45f - 0.004f * static_cast<float>(k);
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = gain * h_x[0 * C + c];
        }
        // Regime 1 (flat/uniform): x[1] is orthogonal/random against all rows
        // Regime 2 (near-tie): 128 rows clustered within ~1e-5 of the peak on x[2]
        for (uint32_t k = 0; k < 128u; ++k) {
            const uint32_t row = 2000u + k;
            const float gain = 0.35f + 1.5e-5f * static_cast<float>(k);
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = gain * h_x[2 * C + c];
        }
        // Regime 3 (adversarial exact ties + last-row peak): rows 4090..4095 have IDENTICAL weights aligned with x[3]!
        for (uint32_t row = 4090u; row < R; ++row) {
            for (uint32_t c = 0; c < C; ++c) h_w[static_cast<size_t>(row) * C + c] = 0.55f * h_x[3 * C + c];
        }
        // Regime 4..7: scale & sign diversity (tiny, huge, negative-heavy, sparse)
        for (uint32_t c = 0; c < C; ++c) {
            h_x[4 * C + c] *= 0.02f;
            h_x[5 * C + c] *= 8.0f;
            h_x[6 * C + c] = -std::fabs(h_x[6 * C + c]);
            h_x[7 * C + c] = ((c & 7u) == 0u) ? (h_x[7 * C + c] * 3.0f) : 0.0f;
        }

        auto h_w16 = to_bf16_vec(h_w);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_w16.data(), h_w16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Capture pre-repack full Q6_32 ground truth for B=8 AND individual B=1 regimes!
        std::vector<int32_t> ref_arg8(MAX_B), ref_tk_id8(MAX_B * K);
        std::vector<float> ref_tk_val8(MAX_B * K);
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_ref, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w, d_x, MAX_B, K, d_ws, d_tk_id_ref, d_tk_val_ref, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_arg8.data(), d_arg_ref, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_tk_id8.data(), d_tk_id_ref, MAX_B * K * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_tk_val8.data(), d_tk_val_ref, MAX_B * K * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(ref_arg8[0] == 3991, "Regime 0 peaked argmax expected 3991");
        EXTENSA_ASSERT_MSG(ref_arg8[3] == 4090, "Regime 3 exact-tie argmax expected lowest tied row 4090");

        // Repack in-place under D5b (EXTENSA_LMHEAD_R2=1 -> hi3+gs / lo3 + R_err FP16!)
        ops::lmhead_r2_set_override(1);
        EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(ops::q6_is_bitplane(w) && ops::q6_is_bitplane_hi3(w) && !ops::q6_is_bitplane_hi4(w));

        // 2a. Verify full hi3+lo3 argmax & top-64 are 100% BIT-EXACT vs pre-repack Q6_32!
        std::vector<int32_t> got_arg8(MAX_B), got_tk_id8(MAX_B * K);
        std::vector<float> got_tk_val8(MAX_B * K);
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w, d_x, MAX_B, K, d_ws, d_tk_id_got, d_tk_val_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg8.data(), d_arg_got, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_id8.data(), d_tk_id_got, MAX_B * K * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_val8.data(), d_tk_val_got, MAX_B * K * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_arg8 == ref_arg8, "D5b full hi3+lo3 argmax mismatch vs Q6_32");
        EXTENSA_ASSERT_MSG(got_tk_id8 == ref_tk_id8, "D5b full hi3+lo3 top-64 IDs mismatch vs Q6_32");
        EXTENSA_ASSERT_MSG(std::memcmp(got_tk_val8.data(), ref_tk_val8.data(), MAX_B * K * sizeof(float)) == 0,
                           "D5b full hi3+lo3 top-64 logits not bit-exact vs Q6_32");

        // 2b. Verify screened R2 (B=8 all regimes simultaneously) is 100% BIT-EXACT!
        uint32_t surv_b8 = 0u;
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_got, stream, err, d_surv), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg8.data(), d_arg_got, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_b8, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_arg8 == ref_arg8, "D5b screened R2 B=8 argmax mismatch vs full Q6_32");

        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w, d_x, MAX_B, K, d_ws, d_tk_id_got, d_tk_val_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_id8.data(), d_tk_id_got, MAX_B * K * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_tk_val8.data(), d_tk_val_got, MAX_B * K * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_tk_id8 == ref_tk_id8, "D5b screened R2 B=8 top-64 IDs mismatch vs full Q6_32");
        EXTENSA_ASSERT_MSG(std::memcmp(got_tk_val8.data(), ref_tk_val8.data(), MAX_B * K * sizeof(float)) == 0,
                           "D5b screened R2 B=8 top-64 logits not bit-exact vs full Q6_32");

        // 2c. Verify screened R2 for B=1 individually across all 4 regimes (peaked, flat, near-tie, exact-tie)!
        uint32_t surv_peaked = R;
        for (uint32_t b = 0u; b < 4u; ++b) {
            int32_t arg1 = -1;
            uint32_t s1 = 0u;
            std::vector<int32_t> tk_id1(K);
            std::vector<float> tk_val1(K);
            const float* xb = d_x + static_cast<size_t>(b) * C;
            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_argmax_batch(w, xb, 1u, d_ws, d_arg_got, stream, err, d_surv), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&arg1, d_arg_got, sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&s1, d_surv, sizeof(uint32_t), err), err.c_str());
            if (b == 0u) surv_peaked = s1;
            EXTENSA_ASSERT_MSG(arg1 == ref_arg8[b], "D5b screened R2 B=1 argmax mismatch");

            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w, xb, 1u, K, d_ws, d_tk_id_got, d_tk_val_got, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(tk_id1.data(), d_tk_id_got, K * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(tk_val1.data(), d_tk_val_got, K * sizeof(float), err), err.c_str());
            for (uint32_t k = 0; k < K; ++k) {
                EXTENSA_ASSERT_MSG(tk_id1[k] == ref_tk_id8[b * K + k], "D5b screened R2 B=1 top-64 ID mismatch");
                EXTENSA_ASSERT_MSG(std::memcmp(&tk_val1[k], &ref_tk_val8[b * K + k], sizeof(float)) == 0,
                                   "D5b screened R2 B=1 top-64 logit not bit-exact");
            }
        }
        EXTENSA_ASSERT_MSG(surv_peaked < R / 10u, "D5b screened R2 peaked pruning ratio too weak");

        // 2d. Verify unregister cleans R_err and legacy EXTENSA_LMHEAD_R2=0 hi4 fallback still works!
        ops::q6_unregister_bitplane(w.blocks);
        EXTENSA_ASSERT(!ops::q6_is_bitplane(w) && !ops::q6_is_bitplane_hi3(w));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        ops::lmhead_r2_set_override(0);
        EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(ops::q6_is_bitplane(w) && ops::q6_is_bitplane_hi4(w) && !ops::q6_is_bitplane_hi3(w));
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, MAX_B, d_ws, d_arg_got, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg8.data(), d_arg_got, MAX_B * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(got_arg8 == ref_arg8, "Legacy hi4 fallback argmax mismatch");
        ops::q6_unregister_bitplane(w.blocks);
        ops::lmhead_r2_set_override(-1);

        std::printf("[PASS] d5b_lmhead_r2_bitexact (R=%u, B in {1,8}, peaked/flat/near-tie/exact-tie: 0 argmax diff, 100%% bit-exact top-64, peaked_surv=%u/%u)\n",
                    R, surv_peaked, R);
    }

    // =========================================================================
    // 3. D3: DecodeGraphManager (Per-Layer Pre-MoE CUDA Graph + CUDA 12.8+ IF
    //    Conditional Nodes + Dynamic DecodeGraphParams + all_vram + --idle-sleep cycle)
    // =========================================================================
    {
        constexpr uint32_t B = 4u;
        constexpr uint32_t H = 2048u;
        constexpr uint32_t HQ = Qwen4A3BShape::kQsaQHeads;
        constexpr uint32_t HKV = Qwen4A3BShape::kQsaKvHeads;
        constexpr uint32_t HD = Qwen4A3BShape::kQsaHeadDim;
        constexpr uint32_t NROT = Qwen4A3BShape::kQsaRopeDim;
        constexpr uint32_t IH = Qwen4A3BShape::kIdxQHeads;
        constexpr uint32_t ID = Qwen4A3BShape::kIdxHeadDim;
        constexpr int32_t BUDGET = 64;
        constexpr float EPS = 1e-6f;
        constexpr float THETA = 1000000.0f;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        kernels::QsaKvView kv{};
        kv.layer_idx = 0u;
        kv.q4_kv = false;
        kv.idx_fp8 = true;
        const uint64_t page_bytes = kv.layer_stride();
        auto* d_kv_page = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_kv_page, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, &d_kv_page, sizeof(uint8_t*), stream, err), err.c_str());
        kv.pages = d_kv_ptrs;

        auto* d_qfull = static_cast<float*>(arena.alloc(B * 2u * HQ * HD * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(B * HKV * HD * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(B * HKV * HD * sizeof(float), 256));
        auto* d_idx_qk = static_cast<float*>(arena.alloc(B * (IH + 1u) * ID * sizeof(float), 256));
        auto* d_q_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_k_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_idx_q_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_idx_k_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_q_out = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_idx_tail = static_cast<float*>(arena.alloc(4u * ID * sizeof(float), 256));
        auto* d_idx_scores = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
        auto* d_idx_cells = static_cast<int32_t*>(arena.alloc(B * BUDGET * sizeof(int32_t), 256));
        auto* d_split_buf = static_cast<float*>(arena.alloc(256u * 1024u * sizeof(float), 256));
        auto* d_attn_g = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_attn_e = static_cast<float*>(arena.alloc(B * HQ * HD * sizeof(float), 256));
        auto* d_moe_in = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_moe_gamma = static_cast<float*>(arena.alloc(H * sizeof(float), 256));
        auto* d_moe_g = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_moe_e = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
        auto* d_hits = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_base_e = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

        std::vector<float> h_qfull(B * 2u * HQ * HD), h_k(B * HKV * HD), h_v(B * HKV * HD),
                           h_iqk(B * (IH + 1u) * ID), h_ones_hd(HD, 1.0f), h_ones_id(ID, 1.0f),
                           h_moe_in(B * H), h_moe_gamma(H, 1.0f);
        fill_det(h_qfull, 7011u, 0.4f);
        fill_det(h_k, 7012u, 0.4f);
        fill_det(h_v, 7013u, 0.4f);
        fill_det(h_iqk, 7014u, 0.4f);
        fill_det(h_moe_in, 7015u, 0.5f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k, h_k.data(), h_k.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_v, h_v.data(), h_v.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_qk, h_iqk.data(), h_iqk.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_q_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_q_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_k_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_in, h_moe_in.data(), h_moe_in.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_gamma, h_moe_gamma.data(), H * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, err), err.c_str());

        // Pre-populate 140 KV tokens so sparse (> budget=64) has real pooled blocks!
        for (int32_t p = 0; p < 140; p += static_cast<int32_t>(B)) {
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, p, B, HQ, HKV, HD, NROT, EPS, THETA, stream, err, kv), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                p, B, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, err, kv), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        void* h_pinned_d2h = nullptr;
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_small(h_pinned_d2h, B * sizeof(float), err), err.c_str());
        void* ev_router = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev_router, err), err.c_str());

        // Toggle check
        decode_graph_set_override(0);
        EXTENSA_ASSERT(!decode_graph_enabled());
        decode_graph_set_override(1);
        EXTENSA_ASSERT(decode_graph_enabled());
        decode_graph_set_override(-1);

        DecodeGraphManager graphs;
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());
        EXTENSA_ASSERT(graphs.is_initialized());

        auto make_key = [&]() {
            DecodeGraphKey k{};
            k.batch = B;
            k.idx_scores_ptr = d_idx_scores;
            k.stream_ptr = stream;
            return k;
        };

        auto run_round_and_verify = [&](int32_t base_pos, bool is_sparse, uint32_t n_hits) {
            DecodeGraphParams p{};
            p.base_pos = base_pos;
            p.n_tok = B;
            p.is_sparse = is_sparse ? 1u : 0u;
            p.has_hits = n_hits > 0u ? 1u : 0u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_hits, &n_hits, sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &base_pos, sizeof(int32_t), stream, err), err.c_str());
            // Poison d_moe_g with non-zero bytes so the hits==0 ELSE branch memset is genuinely tested!
            std::vector<float> poison(B * H, 123.456f);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_g, poison.data(), B * H * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_moe_e, poison.data(), B * H * sizeof(float), stream, err), err.c_str());

            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = true;
            cbs.has_conditional_hits = true;
            cbs.d_num_unique_hits = d_hits;
            const int32_t* d_bp = graphs.device_base_pos_ptr();
            cbs.record_pre_branch = [&](std::string& rerr) {
                if (!kernels::qsa_prep_qkv_rope_i8_window(
                        d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                        nullptr, nullptr, nullptr, nullptr, base_pos, B, HQ, HKV, HD, NROT, EPS, THETA,
                        stream, rerr, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_bp)) return false;
                return kernels::qsa_indexer_append_k_window(
                    d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                    base_pos, B, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, rerr, kv, 0u, nullptr, 0, nullptr, TreeSpecDesc{}, 0ull, d_bp);
            };
            cbs.record_qsa_dense = [&](std::string& rerr) {
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    base_pos, B, HQ, HKV, HD, stream, rerr, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
            };
            cbs.record_qsa_sparse = [&](std::string& rerr) {
                if (!kernels::qsa_indexer_select_window(
                        d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr,
                        d_idx_scores, 512u, d_idx_cells, base_pos, B, BUDGET, IH, ID, NROT, EPS, THETA,
                        stream, rerr, kv, 0u, 0, nullptr, false, false, nullptr, TreeSpecDesc{}, d_bp)) return false;
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    base_pos, B, HQ, HKV, HD, stream, rerr, d_idx_cells, BUDGET, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
            };
            cbs.record_post_qsa_to_shared = [&](std::string& rerr) {
                if (!cuda_copy_d2h_async(h_pinned_d2h, d_attn_g, B * sizeof(float), stream, rerr)) return false;
                return cuda_event_record_external(ev_router, stream, rerr);
            };
            cbs.record_moe_hits = [&](std::string& rerr) {
                return kernels::rmsnorm_per_stream(d_moe_in, d_moe_gamma, d_moe_g, H, 1u, EPS, stream, rerr, B);
            };
            cbs.record_moe_zero = [&](std::string& rerr) {
                return cuda_memset_zero_async(d_moe_g, B * H * sizeof(float), stream, rerr);
            };

            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(make_key(), 3u, is_sparse, cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_sync(ev_router, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            // Eager reference using exact same kernels & device base_pos
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, base_pos, B, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                base_pos, B, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, err, kv, 0u, nullptr, 0, nullptr, TreeSpecDesc{}, 0ull, d_base_e), err.c_str());
            if (!is_sparse) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                    base_pos, B, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr,
                    d_idx_scores, 512u, d_idx_cells, base_pos, B, BUDGET, IH, ID, NROT, EPS, THETA,
                    stream, err, kv, 0u, 0, nullptr, false, false, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                    base_pos, B, HQ, HKV, HD, stream, err, d_idx_cells, BUDGET, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            }
            if (n_hits > 0u) {
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_moe_in, d_moe_gamma, d_moe_e, H, 1u, EPS, stream, err, B), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_moe_e, B * H * sizeof(float), stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(B * HQ * HD), ae(B * HQ * HD), mg(B * H), me(B * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mg.data(), d_moe_g, mg.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(me.data(), d_moe_e, me.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "D3 CUDA Graph QSA output not 0.00e+00 bit-exact vs eager");
            if (graphs.uses_conditional_nodes() || n_hits > 0u) {
                EXTENSA_ASSERT_MSG(std::memcmp(mg.data(), me.data(), mg.size() * sizeof(float)) == 0,
                                   "D3 CUDA Graph conditional MoE output not 0.00e+00 bit-exact vs eager");
            }
        };

        // Round 1: dense + hits > 0 (captures graph #1)
        run_round_and_verify(/*base_pos=*/16, /*is_sparse=*/false, /*n_hits=*/4u);
        // Round 2: dense + hits == 0 (tests conditional IF/ELSE hits branch, ZERO recapture!)
        run_round_and_verify(/*base_pos=*/40, /*is_sparse=*/false, /*n_hits=*/0u);
        // Round 3: sparse (> budget=64) + hits > 0 (tests conditional dense->sparse IF branch, ZERO recapture on CUDA 12.8+!)
        run_round_and_verify(/*base_pos=*/128, /*is_sparse=*/true, /*n_hits=*/3u);
        if (graphs.uses_conditional_nodes()) {
            EXTENSA_ASSERT_MSG(graphs.total_captures() == 1u,
                               "D3 CUDA 12.8+ conditional IF graph should require only 1 capture across dense/sparse + hits/0");
            EXTENSA_ASSERT_MSG(graphs.total_replays() == 3u, "Expected 3 graph replays");
        }

        // Exercise all_vram 40-layer verify graph hook (dense -> sparse)
        {
            DecodeGraphKey av_key = make_key();
            av_key.all_vram = true;
            DecodeGraphManager::AllVramLayerCallbacks av_cbs{};
            av_cbs.is_qsa_layer = [](uint32_t l) { return l == 3u; };
            av_cbs.record_pre_qsa = [&](uint32_t l, std::string& rerr) {
                if (l != 3u) return true;
                const int32_t* d_bp = graphs.device_base_pos_ptr();
                if (!kernels::qsa_prep_qkv_rope_i8_window(
                        d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                        nullptr, nullptr, nullptr, nullptr, 16, B, HQ, HKV, HD, NROT, EPS, THETA,
                        stream, rerr, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_bp)) return false;
                return kernels::qsa_indexer_append_k_window(
                    d_idx_qk, (IH + 1u) * ID, IH * ID, d_idx_k_ln, d_idx_tail, nullptr,
                    16, B, ID, NROT, EPS, THETA, nullptr, 0, 0, stream, rerr, kv, 0u, nullptr, 0, nullptr, TreeSpecDesc{}, 0ull, d_bp);
            };
            av_cbs.record_qsa_body = [&](uint32_t l, bool sparse, std::string& rerr) {
                if (l != 3u) return true;
                const int32_t* d_bp = graphs.device_base_pos_ptr();
                if (!sparse) {
                    return kernels::qsa_gqa_decode_i8_gated_window(
                        d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                        16, B, HQ, HKV, HD, stream, rerr, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
                }
                if (!kernels::qsa_indexer_select_window(
                        d_idx_qk, (IH + 1u) * ID, d_idx_q_ln, nullptr,
                        d_idx_scores, 512u, d_idx_cells, 128, B, BUDGET, IH, ID, NROT, EPS, THETA,
                        stream, rerr, kv, 0u, 0, nullptr, false, false, nullptr, TreeSpecDesc{}, d_bp)) return false;
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    128, B, HQ, HKV, HD, stream, rerr, d_idx_cells, BUDGET, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
            };
            av_cbs.record_post_qsa = [&](uint32_t l, std::string& rerr) {
                if (l != 39u) return true;
                return kernels::rmsnorm_per_stream(d_moe_in, d_moe_gamma, d_moe_g, H, 1u, EPS, stream, rerr, B);
            };
            DecodeGraphParams p{};
            p.base_pos = 128;
            p.n_tok = B;
            p.is_sparse = 1u;
            p.has_hits = 1u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_all_vram_verify(av_key, true, av_cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        }

        // Simulate --idle-sleep teardown & wake cycle: destroy all graphs, re-init, and verify 0.00e+00 parity!
        graphs.release();
        EXTENSA_ASSERT(!graphs.is_initialized() && graphs.cached_bucket_count() == 0u);
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());
        EXTENSA_ASSERT(graphs.is_initialized());
        run_round_and_verify(/*base_pos=*/24, /*is_sparse=*/false, /*n_hits=*/2u);
        run_round_and_verify(/*base_pos=*/132, /*is_sparse=*/true, /*n_hits=*/0u);
        graphs.release();

        cuda_event_destroy(ev_router);
        cuda_free_pinned_small(h_pinned_d2h);
        std::printf("[PASS] d3_decode_graph_parity (cond_if=%d, dense->sparse + hits>0/0 + all_vram + idle-sleep rebuild: 0.00e+00 bit-exact)\n",
                    cuda_graph_conditionals_supported() ? 1 : 0);
    }

    // =========================================================================
    // 4. qwengine 2.0: 8-CTA/SM Streaming NVFP4 MoE Decode Parity
    //    (EXTENSA_MOE_STREAM8=1 vs 0 across B in {1,2,4,8}, softcap, zero_out,
    //     and dynamic *num_unique_dev including 0 hits!)
    // =========================================================================
    {
        using S = Qwen4A3BShape;
        constexpr uint32_t H = S::kHiddenSize;  // 2048
        constexpr uint32_t I = S::kMoeInter;    // 512
        constexpr uint32_t NUM_EXP = 16u;
        constexpr uint32_t MAX_B = 8u;
        constexpr uint32_t TOPK = 8u;
        constexpr uint32_t MAX_PAIRS = MAX_B * TOPK;

        VramArena arena;
        const uint64_t arena_bytes =
            static_cast<uint64_t>(NUM_EXP) * S::kExpertSlotBytes + (16ull << 20);
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());

        auto* d_slots_buf = static_cast<uint8_t*>(
            arena.alloc(static_cast<uint64_t>(NUM_EXP) * S::kExpertSlotBytes, 256));
        auto* d_unique_slots = static_cast<const uint8_t**>(arena.alloc(NUM_EXP * sizeof(const uint8_t*), 256));
        auto* d_unique_off = static_cast<uint32_t*>(arena.alloc(NUM_EXP * sizeof(uint32_t), 256));
        auto* d_unique_cnt = static_cast<uint32_t*>(arena.alloc(NUM_EXP * sizeof(uint32_t), 256));
        auto* d_pair_tok = static_cast<uint32_t*>(arena.alloc(MAX_PAIRS * sizeof(uint32_t), 256));
        auto* d_pair_w = static_cast<float*>(arena.alloc(MAX_PAIRS * sizeof(float), 256));
        auto* d_num_unique = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_x = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_x_f16 = static_cast<uint16_t*>(arena.alloc(MAX_B * H * sizeof(uint16_t), 256));
        auto* d_inter = static_cast<float*>(arena.alloc(MAX_PAIRS * I * sizeof(float), 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));
        auto* d_out_s8 = static_cast<float*>(arena.alloc(MAX_B * H * sizeof(float), 256));

        // Populate deterministic NVFP4 expert slots (finite E2M1 codes + finite positive E4M3 scales + meta)
        std::vector<uint8_t> h_slot(S::kExpertSlotBytes);
        for (uint32_t e = 0u; e < NUM_EXP; ++e) {
            std::memset(h_slot.data(), 0, h_slot.size());
            uint32_t st = 0x51A70001u ^ (e * 0x9E3779B9u);
            auto next_u32 = [&]() -> uint32_t {
                st = st * 1664525u + 1013904223u;
                return st;
            };
            auto fill_fp4_data = [&](uint64_t off, uint64_t bytes) {
                for (uint64_t i = 0; i < bytes; ++i) h_slot[off + i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            };
            auto fill_fp8_scales = [&](uint64_t off, uint64_t bytes) {
                // Finite positive E4M3 codes in [0x20..0x48] (~0.0625 .. 2.0) to stay well within FP16 range
                for (uint64_t i = 0; i < bytes; ++i) {
                    h_slot[off + i] = static_cast<uint8_t>(0x24u + (next_u32() % 24u));
                }
            };
            fill_fp4_data(S::kGateDataOff, S::kGateDataBytes);
            fill_fp8_scales(S::kGateScaleOff, S::kGateScaleBytes);
            fill_fp4_data(S::kUpDataOff, S::kUpDataBytes);
            fill_fp8_scales(S::kUpScaleOff, S::kUpScaleBytes);
            fill_fp4_data(S::kDownDataOff, S::kDownDataBytes);
            fill_fp8_scales(S::kDownScaleOff, S::kDownScaleBytes);
            struct MetaLocal { float gi, gw, ui, uw, di, dw; } m{
                1.0f, 0.015f + 0.002f * static_cast<float>(e & 3u),
                1.0f, 0.014f + 0.002f * static_cast<float>((e + 1u) & 3u),
                1.0f, 0.012f + 0.001f * static_cast<float>((e + 2u) & 3u)
            };
            std::memcpy(h_slot.data() + S::kMetaOff, &m, sizeof(m));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(
                d_slots_buf + static_cast<size_t>(e) * S::kExpertSlotBytes,
                h_slot.data(), h_slot.size(), stream, err), err.c_str());
        }

        std::vector<float> h_x(MAX_B * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ 0xA531u;
            h_x[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());

        double worst_abs = 0.0;
        double worst_cos = 1.0;
        const uint32_t batches[4] = {1u, 2u, 4u, 8u};
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            const uint32_t B = batches[bi];
            // Build realistic grouped routing: each token picks 8 distinct experts out of NUM_EXP.
            std::vector<std::vector<std::pair<uint32_t, float>>> exp_pairs(NUM_EXP);
            for (uint32_t t = 0u; t < B; ++t) {
                for (uint32_t k = 0u; k < TOPK; ++k) {
                    const uint32_t e = (t * 3u + k * 2u + (k >= 4u ? 1u : 0u)) % NUM_EXP;
                    const float w = 0.25f - 0.02f * static_cast<float>(k);
                    exp_pairs[e].push_back({t, w});
                }
            }
            std::vector<const uint8_t*> h_uslots;
            std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
            std::vector<float> h_pw;
            for (uint32_t e = 0u; e < NUM_EXP; ++e) {
                if (exp_pairs[e].empty()) continue;
                h_uslots.push_back(d_slots_buf + static_cast<size_t>(e) * S::kExpertSlotBytes);
                h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
                h_ucnt.push_back(static_cast<uint32_t>(exp_pairs[e].size()));
                for (auto [tok, w] : exp_pairs[e]) {
                    h_ptok.push_back(tok);
                    h_pw.push_back(w);
                }
            }
            const uint32_t num_u = static_cast<uint32_t>(h_uslots.size());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_slots, h_uslots.data(), num_u * sizeof(const uint8_t*), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_off, h_uoff.data(), num_u * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_unique_cnt, h_ucnt.data(), num_u * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pair_tok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pair_w, h_pw.data(), h_pw.size() * sizeof(float), stream, err), err.c_str());

            for (int cfg = 0; cfg < 4; ++cfg) {
                const bool zero_out = (cfg != 1);
                const bool use_softcap = (cfg == 2);
                const bool zero_hits_dev = (cfg == 3);
                const uint32_t dyn_u = zero_hits_dev ? 0u : num_u;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_num_unique, &dyn_u, sizeof(uint32_t), stream, err), err.c_str());

                std::vector<float> init_out(B * H, zero_out ? 77.0f : 0.125f);
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_out_ref, init_out.data(), init_out.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_out_s8, init_out.data(), init_out.size() * sizeof(float), stream, err), err.c_str());

                ops::set_moe_stream8_override(0);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_unique_slots, d_unique_off, d_unique_cnt, num_u, d_pair_tok, d_pair_w,
                    d_x, d_inter, d_out_ref, B, H, I,
                    S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream, err,
                    zero_out, d_x_f16, /*x_f16_ready=*/false,
                    zero_hits_dev ? d_num_unique : nullptr,
                    use_softcap ? 7.0f : 0.0f, use_softcap ? 7.0f : 0.0f), err.c_str());

                ops::set_moe_stream8_override(1);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_unique_slots, d_unique_off, d_unique_cnt, num_u, d_pair_tok, d_pair_w,
                    d_x, d_inter, d_out_s8, B, H, I,
                    S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, stream, err,
                    zero_out, d_x_f16, /*x_f16_ready=*/true,
                    zero_hits_dev ? d_num_unique : nullptr,
                    use_softcap ? 7.0f : 0.0f, use_softcap ? 7.0f : 0.0f), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> h_ref(B * H), h_s8(B * H);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_s8.data(), d_out_s8, h_s8.size() * sizeof(float), err), err.c_str());

                double max_abs = 0.0, dot = 0.0, nr = 0.0, ns = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    const double diff = std::abs(static_cast<double>(h_ref[i]) - static_cast<double>(h_s8[i]));
                    if (diff > max_abs) max_abs = diff;
                    dot += static_cast<double>(h_ref[i]) * static_cast<double>(h_s8[i]);
                    nr += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
                    ns += static_cast<double>(h_s8[i]) * static_cast<double>(h_s8[i]);
                }
                const double cos = (nr > 0.0 && ns > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ns))) : 1.0;
                if (max_abs > worst_abs) worst_abs = max_abs;
                if (cos < worst_cos) worst_cos = cos;
                EXTENSA_ASSERT_MSG(max_abs < 1e-3, "EXTENSA_MOE_STREAM8 max_abs_err >= 1e-3 vs legacy f16_tc");
                EXTENSA_ASSERT_MSG(cos >= 0.99999, "EXTENSA_MOE_STREAM8 cosine < 0.99999 vs legacy f16_tc");
            }
        }
        ops::set_moe_stream8_override(-1);
        std::printf("[PASS] qw2_moe_stream8_parity (B in {1,2,4,8}, zero_out/accum/softcap/0-hits: worst_abs=%.2e, min_cos=%.7f)\n",
                    worst_abs, worst_cos);
    }

    // =========================================================================
    // 5. qwengine 2.0 (f7fd539): Router Top-8 Before Softmax Parity
    // =========================================================================
    {
        constexpr uint32_t B = 8u;
        constexpr uint32_t E = 256u;
        constexpr uint32_t K = 8u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(1ull << 20, err), err.c_str());
        auto* d_logits = static_cast<float*>(arena.alloc(B * E * sizeof(float), 256));
        auto* d_ids_ref = static_cast<int32_t*>(arena.alloc(B * K * sizeof(int32_t), 256));
        auto* d_w_ref = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
        auto* d_ids_fast = static_cast<int32_t*>(arena.alloc(B * K * sizeof(int32_t), 256));
        auto* d_w_fast = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));

        std::vector<float> h_logits(B * E);
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t h = (t * 7919u + e * 2654435761u) ^ 0x13579BDFu;
                h_logits[t * E + e] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 8.0f;
            }
            if (t == 1u) {
                // Exact tie-breaking test: lower expert ID must win identically!
                h_logits[t * E + 17u] = 12.5f;
                h_logits[t * E + 42u] = 12.5f;
                h_logits[t * E + 99u] = 12.5f;
                h_logits[t * E + 200u] = 12.5f;
            } else if (t == 2u) {
                // High-dynamic-range logit test
                for (uint32_t e = 0u; e < E; ++e) h_logits[t * E + e] *= 6.0f;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_logits, h_logits.data(), h_logits.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_logits, d_ids_ref, d_w_ref, stream, err, B), err.c_str());
        ops::set_router_top8_first_override(1);
        EXTENSA_ASSERT_MSG(ops::moe_router_top8_fast(d_logits, d_ids_fast, d_w_fast, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<int32_t> id_r(B * K), id_f(B * K);
        std::vector<float> w_r(B * K), w_f(B * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(id_r.data(), d_ids_ref, id_r.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(id_f.data(), d_ids_fast, id_f.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(w_r.data(), d_w_ref, w_r.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(w_f.data(), d_w_fast, w_f.size() * sizeof(float), err), err.c_str());
        double max_w_diff = 0.0;
        for (size_t i = 0; i < id_r.size(); ++i) {
            EXTENSA_ASSERT_MSG(id_r[i] == id_f[i], "Router top-8-before-softmax expert ID mismatch");
            const double d = std::abs(static_cast<double>(w_r[i]) - static_cast<double>(w_f[i]));
            if (d > max_w_diff) max_w_diff = d;
        }
        EXTENSA_ASSERT_MSG(max_w_diff < 1e-6, "Router top-8-before-softmax weight drift >= 1e-6");
        ops::set_router_top8_first_override(-1);
        std::printf("[PASS] qw2_router_top8_first_parity (B=%u incl. exact ties & high-range: 100%% exact IDs, max_w_diff=%.2e)\n",
                    B, max_w_diff);
    }

    // =========================================================================
    // 6. qwengine 2.0 (b6cdace): Deferred GDN Fold Parity (Pre-computed QKV +
    //    B6 Inline-Conv + Device-resident accepted_dev + Tree Fallback)
    // =========================================================================
    {
        using S = Qwen4A3BShape;
        constexpr uint32_t HK = S::kGdnKeyHeads;   // 16
        constexpr uint32_t HV = S::kGdnValHeads;   // 32
        constexpr uint32_t HD = S::kGdnHeadDim;    // 128
        constexpr uint32_t KDIM = S::kGdnKeyDim;   // 2048
        constexpr uint32_t QKV = S::kGdnQkvDim;    // 8192
        constexpr uint32_t MAX_W = 8u;
        constexpr float EPS = 1e-6f;
        constexpr size_t STATE_ELEMS = static_cast<size_t>(HV) * HD * HD;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

        auto* d_state_init = static_cast<uint16_t*>(arena.alloc(STATE_ELEMS * sizeof(uint16_t), 256));
        auto* d_state_ref = static_cast<uint16_t*>(arena.alloc(STATE_ELEMS * sizeof(uint16_t), 256));
        auto* d_state_def = static_cast<uint16_t*>(arena.alloc(STATE_ELEMS * sizeof(uint16_t), 256));
        auto* d_p_conv_in = static_cast<float*>(arena.alloc(MAX_W * QKV * sizeof(float), 256));
        auto* d_p_qkv = static_cast<float*>(arena.alloc(MAX_W * QKV * sizeof(float), 256));
        auto* d_p_gate = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_p_beta = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_c_qkv = static_cast<float*>(arena.alloc(MAX_W * QKV * sizeof(float), 256));
        auto* d_c_gate = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_c_beta = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_conv_hist = static_cast<float*>(arena.alloc(QKV * 3u * sizeof(float), 256));
        auto* d_conv_w = static_cast<float*>(arena.alloc(QKV * 4u * sizeof(float), 256));
        auto* d_conv_w_ptr_arr = static_cast<const float**>(arena.alloc(sizeof(const float*), 256));
        auto* d_z = static_cast<float*>(arena.alloc(MAX_W * HV * HD * sizeof(float), 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(MAX_W * HV * HD * sizeof(float), 256));
        auto* d_out_def = static_cast<float*>(arena.alloc(MAX_W * HV * HD * sizeof(float), 256));
        auto* d_raw_scratch = static_cast<float*>(arena.alloc(MAX_W * HV * HD * sizeof(float), 256));
        auto* d_acc_dev = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_dummy_a = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_dummy_b = static_cast<float*>(arena.alloc(MAX_W * HV * sizeof(float), 256));
        auto* d_dt_bias = static_cast<float*>(arena.alloc(HV * sizeof(float), 256));
        auto* d_a_neg = static_cast<float*>(arena.alloc(HV * sizeof(float), 256));

        auto fill_vec = [](std::vector<float>& v, uint32_t seed, float sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                v[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
            }
        };

        std::vector<uint16_t> h_sinit(STATE_ELEMS);
        for (size_t i = 0; i < STATE_ELEMS; ++i) {
            // Simple FP16 values in [-0.25, +0.25] using valid FP16 bit patterns (exp=11..13)
            const uint32_t h = static_cast<uint32_t>(i * 2246822519u) ^ 0x3377u;
            const uint16_t sign = static_cast<uint16_t>((h & 1u) << 15);
            const uint16_t exp = static_cast<uint16_t>((11u + ((h >> 1) & 1u)) << 10);
            const uint16_t mant = static_cast<uint16_t>((h >> 2) & 0x3FFu);
            h_sinit[i] = static_cast<uint16_t>(sign | exp | mant);
        }
        std::vector<float> h_p_cin(MAX_W * QKV), h_c_qkv(MAX_W * QKV), h_hist(QKV * 3u), h_cw(QKV * 4u);
        std::vector<float> h_pg(MAX_W * HV), h_pb(MAX_W * HV), h_cg(MAX_W * HV), h_cb(MAX_W * HV);
        std::vector<float> h_z(MAX_W * HV * HD), h_gam(HD, 1.0f);
        std::vector<float> h_da(MAX_W * HV, -0.5f), h_db(MAX_W * HV, 0.2f), h_dt(HV, 0.1f), h_an(HV, -0.3f);
        fill_vec(h_p_cin, 8101u, 0.5f);
        fill_vec(h_c_qkv, 8102u, 0.4f);
        fill_vec(h_hist, 8103u, 0.3f);
        fill_vec(h_cw, 8104u, 0.25f);
        fill_vec(h_z, 8105u, 0.6f);
        for (size_t i = 0; i < h_pg.size(); ++i) {
            h_pg[i] = -0.15f - 0.05f * static_cast<float>(i & 7u);
            h_pb[i] = 0.2f + 0.05f * static_cast<float>((i + 3u) & 7u);
            h_cg[i] = -0.10f - 0.04f * static_cast<float>((i + 1u) & 7u);
            h_cb[i] = 0.25f + 0.04f * static_cast<float>((i + 2u) & 7u);
        }

        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_state_init, h_sinit.data(), h_sinit.size() * sizeof(uint16_t), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_p_conv_in, h_p_cin.data(), h_p_cin.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_c_qkv, h_c_qkv.data(), h_c_qkv.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_conv_hist, h_hist.data(), h_hist.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_conv_w, h_cw.data(), h_cw.size() * sizeof(float), stream, err), err.c_str());
        const float* h_cw_ptr = d_conv_w;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_conv_w_ptr_arr, &h_cw_ptr, sizeof(const float*), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_p_gate, h_pg.data(), h_pg.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_p_beta, h_pb.data(), h_pb.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_c_gate, h_cg.data(), h_cg.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_c_beta, h_cb.data(), h_cb.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_z, h_z.data(), h_z.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_gamma, h_gam.data(), h_gam.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_dummy_a, h_da.data(), h_da.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_dummy_b, h_db.data(), h_db.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_dt_bias, h_dt.data(), h_dt.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_a_neg, h_an.data(), h_an.size() * sizeof(float), stream, err), err.c_str());

        // Compute exact post-conv/L2-norm pending QKV from d_p_conv_in so pre-computed & inline modes agree!
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(
            d_conv_hist, d_p_conv_in, d_conv_w, d_p_qkv, MAX_W, QKV, nullptr, 0, 0, stream, err, /*write_hist=*/false), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(
            d_p_qkv, d_dummy_a, d_dummy_b, d_dt_bias, d_a_neg, d_p_gate, d_p_beta,
            MAX_W, QKV, KDIM, HK, HV, HD, EPS, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(
            d_c_qkv, d_dummy_a, d_dummy_b, d_dt_bias, d_a_neg, d_c_gate, d_c_beta,
            MAX_W, QKV, KDIM, HK, HV, HD, EPS, stream, err), err.c_str());

        auto f16_to_f32_host = [](uint16_t h) -> float {
            const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x3FFu;
            uint32_t f = 0u;
            if (e == 0u) {
                if (m == 0u) {
                    f = s;
                } else {
                    float v = static_cast<float>(m) * (1.0f / 16777216.0f);
                    return s ? -v : v;
                }
            } else if (e == 31u) {
                f = s | 0x7F800000u | (m << 13);
            } else {
                f = s | ((e + 112u) << 23) | (m << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &f, sizeof(float));
            return out;
        };

        double worst_out_err = 0.0;
        double worst_state_err = 0.0;
        uint32_t worst_verify_state_ulp = 0u;
        // Mode 0: pre-computed qkv + write_state=false (verify)
        // Mode 1: pre-computed qkv + accepted_dev (device ptr) + write_state=true (T=1 decode)
        // Mode 2: B6 inline-conv (qkv_dev==nullptr) + write_state=false (verify)
        for (int mode = 0; mode < 3; ++mode) {
            const uint32_t pend_acc = (mode == 0) ? 5u : ((mode == 1) ? 3u : 4u);
            const uint32_t cur_b = (mode == 1) ? 1u : 4u;
            const bool write_st = (mode == 1);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_ref, d_state_init, STATE_ELEMS * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_def, d_state_init, STATE_ELEMS * sizeof(uint16_t), stream, err), err.c_str());

            // Eager reference: separate commit pass + recurrent_window_f16
            if (mode == 2) {
                EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16_inline(
                    d_state_ref, STATE_ELEMS, d_p_conv_in, d_conv_hist, QKV * 3u, d_conv_w_ptr_arr,
                    d_p_gate, d_p_beta, 1u, MAX_W, pend_acc, QKV, KDIM, HK, HV, EPS, stream, err), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                    d_state_ref, STATE_ELEMS, d_p_qkv, d_p_gate, d_p_beta,
                    1u, MAX_W, pend_acc, QKV, KDIM, HK, HV, stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                d_state_ref, d_c_qkv, d_c_gate, d_c_beta, d_out_ref, cur_b, QKV, KDIM, HK, HV,
                stream, err, d_z, d_gamma, EPS, write_st, d_raw_scratch), err.c_str());

            // Fused deferred fold: cp.async-overlapped pending fold + current window in ONE kernel!
            kernels::GdnDeferredFoldDesc desc{};
            if (mode == 2) {
                desc.qkv_dev = nullptr;
                desc.conv_in_dev = d_p_conv_in;
                desc.conv_hist_dev = d_conv_hist;
                desc.conv_w_dev = d_conv_w;
                desc.conv_eps = EPS;
            } else {
                desc.qkv_dev = d_p_qkv;
            }
            desc.gate_dev = d_p_gate;
            desc.beta_dev = d_p_beta;
            if (mode == 1) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_acc_dev, &pend_acc, sizeof(uint32_t), stream, err), err.c_str());
                desc.accepted_dev = d_acc_dev;
                desc.accepted = 0u;
            } else {
                desc.accepted = pend_acc;
            }

            kernels::gdn_deferred_fold_set_override(1);
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16_deferred(
                d_state_def, d_c_qkv, d_c_gate, d_c_beta, d_out_def, cur_b, QKV, KDIM, HK, HV,
                stream, err, &desc, d_z, d_gamma, EPS, write_st, d_raw_scratch), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> o_ref(cur_b * HV * HD), o_def(cur_b * HV * HD);
            std::vector<uint16_t> s_ref(STATE_ELEMS), s_def(STATE_ELEMS);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_def.data(), d_out_def, o_def.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(s_ref.data(), d_state_ref, s_ref.size() * sizeof(uint16_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(s_def.data(), d_state_def, s_def.size() * sizeof(uint16_t), err), err.c_str());

            double max_o = 0.0;
            for (size_t i = 0; i < o_ref.size(); ++i) {
                const double d = std::abs(static_cast<double>(o_ref[i]) - static_cast<double>(o_def[i]));
                if (d > max_o) max_o = d;
            }
            double max_s = 0.0;
            uint32_t max_ulp = 0u;
            for (size_t i = 0; i < STATE_ELEMS; ++i) {
                const double ds = std::abs(static_cast<double>(f16_to_f32_host(s_ref[i])) -
                                           static_cast<double>(f16_to_f32_host(s_def[i])));
                if (ds > max_s) max_s = ds;
                if (!write_st) {
                    const uint32_t u = (s_ref[i] > s_def[i]) ? (s_ref[i] - s_def[i]) : (s_def[i] - s_ref[i]);
                    if (u > max_ulp) max_ulp = u;
                }
            }
            if (max_o > worst_out_err) worst_out_err = max_o;
            if (max_s > worst_state_err) worst_state_err = max_s;
            if (!write_st && max_ulp > worst_verify_state_ulp) worst_verify_state_ulp = max_ulp;
            EXTENSA_ASSERT_MSG(max_o < 5e-4, "Deferred GDN fold output parity error >= 5e-4");
            EXTENSA_ASSERT_MSG(max_s < 1e-3, "Deferred GDN fold state parity error >= 1e-3");
            if (!write_st) {
                EXTENSA_ASSERT_MSG(max_ulp == 0u, "Deferred GDN fold verify committed state not 0-ULP bit-exact");
            }
        }
        kernels::gdn_deferred_fold_set_override(-1);
        std::printf("[PASS] qw2_gdn_deferred_fold_parity (precomp/dev-cnt/B6-inline: max_out_err=%.2e, max_state_err=%.2e, verify_state_ulp=%u)\n",
                    worst_out_err, worst_state_err, worst_verify_state_ulp);
    }

    // =========================================================================
    // 7. DECODE_GRAPH Variable-V (V=1..8 Causal Verify Trimming) + KV-Page
    //    Mutation + Back-to-Back Param Ring + Safe Eviction Stress Test
    // =========================================================================
    {
        constexpr uint32_t HQ = Qwen4A3BShape::kQsaQHeads;
        constexpr uint32_t HKV = Qwen4A3BShape::kQsaKvHeads;
        constexpr uint32_t HD = Qwen4A3BShape::kQsaHeadDim;
        constexpr uint32_t IH = Qwen4A3BShape::kIdxQHeads;
        constexpr uint32_t ID = Qwen4A3BShape::kIdxHeadDim;
        constexpr uint32_t NROT = Qwen4A3BShape::kQsaRopeDim;
        constexpr uint32_t MAX_V = 8u;
        constexpr float EPS = 1e-6f;
        constexpr double THETA = 10000000.0;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        const kernels::QsaKvView kv_layout{nullptr, 0u, nullptr, /*q4_kv=*/true, /*idx_fp8=*/true};
        const uint64_t page_bytes = kv_layout.layer_stride();
        auto* d_page0 = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_page1 = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(4u * sizeof(uint8_t*), 256));
        uint8_t* h_ptrs[4] = {d_page0, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, h_ptrs, sizeof(h_ptrs), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_page0, page_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_page1, page_bytes, stream, err), err.c_str());
        const kernels::QsaKvView kv{d_kv_ptrs, 0u, nullptr, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qfull = static_cast<float*>(arena.alloc(MAX_V * HQ * 2u * HD * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(MAX_V * HKV * HD * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(MAX_V * HKV * HD * sizeof(float), 256));
        auto* d_q_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_k_norm = static_cast<float*>(arena.alloc(HD * sizeof(float), 256));
        auto* d_q_out = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_idx_qk = static_cast<float*>(arena.alloc(MAX_V * (IH + 1u) * ID * sizeof(float), 256));
        auto* d_idx_k_ln = static_cast<float*>(arena.alloc(ID * sizeof(float), 256));
        auto* d_idx_tail = static_cast<float*>(arena.alloc(4u * ID * sizeof(float), 256));
        auto* d_attn_g = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_attn_e = static_cast<float*>(arena.alloc(MAX_V * HQ * HD * sizeof(float), 256));
        auto* d_split_buf = static_cast<float*>(arena.alloc(256u * 1024u * sizeof(float), 256));
        auto* d_base_e = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

        auto fill_v = [](std::vector<float>& vec, uint32_t seed, float sc) {
            for (size_t i = 0; i < vec.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                vec[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
            }
        };
        std::vector<float> h_qf(MAX_V * HQ * 2u * HD), h_k(MAX_V * HKV * HD), h_v(MAX_V * HKV * HD);
        std::vector<float> h_iqk(MAX_V * (IH + 1u) * ID), h_ones_hd(HD, 1.0f), h_ones_id(ID, 1.0f);
        fill_v(h_qf, 9101u, 0.4f); fill_v(h_k, 9102u, 0.4f); fill_v(h_v, 9103u, 0.4f); fill_v(h_iqk, 9104u, 0.4f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_qfull, h_qf.data(), h_qf.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k, h_k.data(), h_k.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_v, h_v.data(), h_v.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_qk, h_iqk.data(), h_iqk.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_q_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_k_norm, h_ones_hd.data(), HD * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_idx_k_ln, h_ones_id.data(), ID * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, err), err.c_str());

        DecodeGraphManager graphs;
        EXTENSA_ASSERT_MSG(graphs.init(err), err.c_str());

        // Exercise ALL V in {1..8} (Causal Verify Trimming): 8 buckets cached, 0 evictions!
        for (uint32_t V = 1u; V <= MAX_V; ++V) {
            const int32_t bp = static_cast<int32_t>(V * 8u);
            DecodeGraphParams p{};
            p.base_pos = bp;
            p.n_tok = V;
            p.is_sparse = 0u;
            p.has_hits = 1u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &bp, sizeof(int32_t), stream, err), err.c_str());

            DecodeGraphKey key{};
            key.batch = V;
            key.q4_kv = true;
            key.kv_page_ptrs = d_kv_ptrs;
            key.gdn_verify_qkv_ptr = nullptr;  // Simulates B6 VRAM-reclaim null d_verify_gdn_qkv_
            key.stream_ptr = stream;

            const int32_t* d_bp = graphs.device_base_pos_ptr();
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = true;
            cbs.record_pre_branch = [&](std::string& rerr) {
                return kernels::qsa_prep_qkv_rope_i8_window(
                    d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                    nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                    stream, rerr, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_bp);
            };
            cbs.record_qsa_dense = [&](std::string& rerr) {
                return kernels::qsa_gqa_decode_i8_gated_window(
                    d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_g,
                    bp, V, HQ, HKV, HD, stream, rerr, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_bp);
            };
            cbs.record_qsa_sparse = cbs.record_qsa_dense;
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 3u, false, cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                bp, V, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(V * HQ * HD), ae(V * HQ * HD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "Variable-V DecodeGraph QSA output not bit-exact vs eager");
        }
        EXTENSA_ASSERT_MSG(graphs.cached_bucket_count() == MAX_V, "Expected all 8 V buckets cached without eviction");
        EXTENSA_ASSERT_MSG(graphs.total_evictions() == 0u, "Expected 0 evictions across V=1..8");

        // KV-page table mutation test: attach page 1 dynamically and replay ALREADY-CAPTURED V=4 graph across
        // page boundary (base_pos = 1022 -> tokens 1022,1023 on page 0 and 1024,1025 on page 1) with 0 recaptures!
        h_ptrs[1] = d_page1;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_kv_ptrs, h_ptrs, sizeof(h_ptrs), stream, err), err.c_str());
        const uint64_t caps_before = graphs.total_captures();
        {
            constexpr uint32_t V = 4u;
            const int32_t bp = 1022;
            DecodeGraphParams p{};
            p.base_pos = bp;
            p.n_tok = V;
            p.is_sparse = 0u;
            p.has_hits = 1u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base_e, &bp, sizeof(int32_t), stream, err), err.c_str());

            DecodeGraphKey key{};
            key.batch = V;
            key.q4_kv = true;
            key.kv_page_ptrs = d_kv_ptrs;
            key.gdn_verify_qkv_ptr = nullptr;
            key.stream_ptr = stream;

            LayerPreMoeCallbacks empty_cbs{};
            empty_cbs.is_qsa = true;
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(key, 3u, false, empty_cbs, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(graphs.total_captures() == caps_before, "KV-page mutation should replay cached V=4 graph without recapture");

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                d_qfull, d_k, d_v, d_q_norm, d_k_norm, d_q_out,
                nullptr, nullptr, nullptr, nullptr, bp, V, HQ, HKV, HD, NROT, EPS, THETA,
                stream, err, kv, 0u, 0, nullptr, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_q_out, nullptr, nullptr, nullptr, nullptr, d_qfull, d_attn_e,
                bp, V, HQ, HKV, HD, stream, err, nullptr, 0, kv, d_split_buf, 0u, 256u * 1024u, TreeSpecDesc{}, d_base_e), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> ag(V * HQ * HD), ae(V * HQ * HD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ag.data(), d_attn_g, ag.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ae.data(), d_attn_e, ae.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(ag.data(), ae.data(), ag.size() * sizeof(float)) == 0,
                               "KV-page boundary replay output not 0.00e+00 bit-exact vs eager");
        }

        // Stress LRU eviction (> kMaxCachedBuckets=16 distinct keys) + back-to-back update_round_params ring safety!
        for (uint32_t k = 0u; k < DecodeGraphManager::kMaxCachedBuckets + 2u; ++k) {
            DecodeGraphParams p{};
            p.base_pos = static_cast<int32_t>(k * 4u);
            p.n_tok = 2u;
            EXTENSA_ASSERT_MSG(graphs.update_round_params(p, stream, err), err.c_str());

            DecodeGraphKey ek{};
            ek.batch = 2u;
            ek.idx_scores_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000u + k * 64u));
            ek.stream_ptr = stream;
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = false;
            cbs.record_pre_branch = [&](std::string& rerr) {
                return cuda_memset_zero_async(d_idx_tail, 4u * ID * sizeof(float), stream, rerr);
            };
            EXTENSA_ASSERT_MSG(graphs.run_or_capture_layer_pre_moe(ek, 0u, false, cbs, stream, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(graphs.cached_bucket_count() == DecodeGraphManager::kMaxCachedBuckets, "Expected bounded LRU bucket table");
        EXTENSA_ASSERT_MSG(graphs.total_evictions() >= 2u, "Expected clean stream-synced LRU evictions");
        graphs.release();
        std::printf("[PASS] qw2_decode_graph_var_v_kv_mutation_stress (V=1..8 cached=8/0-evict, KV page0->page1 replay 0.00e+00, safe LRU eviction)\n");
    }

    // -------------------------------------------------------------------------
    // Phase 2 Blackwell sm_120a Dense / lm_head / HC / Shared / Stream8 Parity & Micro-Timing
    // -------------------------------------------------------------------------
    {
        struct OverrideRestorer {
            ~OverrideRestorer() {
                ops::lmhead_lo2_inc_set_override(-1);
                ops::hc_up_fp8tc_set_override(-1);
                ops::stream_hints_set_override(-1);
                ops::q6_fuse_inputs_set_override(-1);
                ops::pdl_v2_set_override(-1);
                ops::hc_1launch_set_override(-1);
                ops::lmhead_r2_set_override(-1);
            }
        } restore_overrides;

        ops::hc_1launch_set_override(0);
        ops::lmhead_r2_set_override(0);

        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        auto fill_bf16 = [&](std::vector<uint16_t>& v, uint32_t seed, float sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                const float x = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
                v[i] = f32_to_bf16(x);
            }
        };
        auto fill_f32 = [](std::vector<float>& v, uint32_t seed, float sc) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t h = static_cast<uint32_t>(i * 2246822519u) ^ seed;
                v[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * sc;
            }
        };
        auto time_us = [&](auto&& fn, int warmup, int iters) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            void* ev0 = nullptr;
            void* ev1 = nullptr;
            EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int i = 0; i < iters; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            const double ms = cuda_event_elapsed_ms(ev0, ev1);
            cuda_event_destroy(ev0);
            cuda_event_destroy(ev1);
            return (ms * 1000.0) / static_cast<double>(iters);
        };

        // 1. QMMA.SF 2.0x bit-exactness check vs legacy QMMA
        {
            float qmmsf_diff = -1.0f;
            EXTENSA_ASSERT_MSG(ops::qmmsf_bitexact_check(&qmmsf_diff, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(qmmsf_diff == 0.0f, "QMMA.SF must be 0.0 bit-exact with legacy QMMA!");
            std::printf("[PASS] phase2_qmmsf_bitexact (max_abs_diff=%.1e)\n", qmmsf_diff);
        }

        // 2. lo2-only incremental screened lm_head parity (top_k=40, top_k=1, small non-warmup, adversarial uniform) + timing
        {
            constexpr uint32_t B = 8u;
            constexpr uint32_t K = 2048u;
            constexpr uint32_t R = 65536u;
            constexpr uint32_t TOPK = 40u;

            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(420ull * 1024ull * 1024ull, err), err.c_str());
            std::vector<uint16_t> h_w(static_cast<size_t>(R) * K);
            fill_bf16(h_w, 0x51A1u, 0.08f);
            // Boost 48 rows gently (~0.015*sign(x)) so top-40 has realistic T=0.7 survival (~15-30% Pass-2 rows!)
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t j = 0u; j < 48u; ++j) {
                    const uint32_t rr = (j < 8u) ? (b * 200u + j * 17u + 5u) : (2500u + b * 6500u + j * 97u);
                    for (uint32_t k = 0u; k < K; ++k) {
                        const uint32_t h = (k * 2246822519u) ^ (0x9001u + b);
                        const float xv = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f);
                        const float boost = (0.0042f - 0.00004f * static_cast<float>(j)) * (xv >= 0.0f ? 1.0f : -1.0f);
                        h_w[static_cast<size_t>(rr) * K + k] = f32_to_bf16(boost);
                    }
                }
            }
            auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(h_w.size() * sizeof(uint16_t), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w.data(), h_w.size() * sizeof(uint16_t), err), err.c_str());
            ops::Q6Matrix w_q6{};
            w_q6.rows = R;
            w_q6.cols = K;
            w_q6.blocks = static_cast<uint8_t*>(arena.alloc(w_q6.data_bytes(), 256));
            w_q6.row_scales = static_cast<float*>(arena.alloc(w_q6.row_scale_bytes(), 256));
            EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, w_q6.blocks, w_q6.row_scales, R, K, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w_q6, stream, err), err.c_str());

            std::vector<float> h_x(static_cast<size_t>(B) * K);
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t h = (k * 2246822519u) ^ (0x9001u + b);
                    h_x[static_cast<size_t>(b) * K + k] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 1.1f;
                }
            }
            auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());
            const uint64_t scr_bytes = ops::gemv_q6_lmhead_screen_scratch_bytes(R, K, B, 64u);
            void* d_scr = arena.alloc(scr_bytes, 256);
            auto* d_ids_ref = static_cast<int32_t*>(arena.alloc(B * TOPK * sizeof(int32_t), 256));
            auto* d_vals_ref = static_cast<float*>(arena.alloc(B * TOPK * sizeof(float), 256));
            auto* d_ids_inc = static_cast<int32_t*>(arena.alloc(B * TOPK * sizeof(int32_t), 256));
            auto* d_vals_inc = static_cast<float*>(arena.alloc(B * TOPK * sizeof(float), 256));
            auto* d_arg_ref = static_cast<int32_t*>(arena.alloc(B * sizeof(int32_t), 256));
            auto* d_arg_inc = static_cast<int32_t*>(arena.alloc(B * sizeof(int32_t), 256));
            auto* d_surv = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

            // Full unscreened Q6 reference
            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w_q6, d_x, B, TOPK, d_scr, d_ids_ref, d_vals_ref, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(w_q6, d_x, B, d_scr, d_arg_ref, stream, err), err.c_str());
            // New lo2-only incremental screened top-40 + argmax
            ops::lmhead_lo2_inc_set_override(1);
            ops::stream_hints_set_override(1);
            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w_q6, d_x, B, TOPK, d_scr, d_ids_inc, d_vals_inc, stream, err, d_surv), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_argmax_batch(w_q6, d_x, B, d_scr, d_arg_inc, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<int32_t> h_ids_ref(B * TOPK), h_ids_inc(B * TOPK), h_arg_ref(B), h_arg_inc(B);
            std::vector<float> h_vals_ref(B * TOPK), h_vals_inc(B * TOPK);
            uint32_t h_surv = 0u;
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_ref.data(), d_ids_ref, h_ids_ref.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_inc.data(), d_ids_inc, h_ids_inc.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_vals_ref.data(), d_vals_ref, h_vals_ref.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_vals_inc.data(), d_vals_inc, h_vals_inc.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_arg_ref.data(), d_arg_ref, B * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_arg_inc.data(), d_arg_inc, B * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&h_surv, d_surv, sizeof(uint32_t), err), err.c_str());

            float max_logit_diff = 0.0f;
            for (size_t i = 0; i < B * TOPK; ++i) {
                EXTENSA_ASSERT_MSG(h_ids_inc[i] == h_ids_ref[i], "lo2-inc top-40 ID mismatch vs full unscreened Q6!");
                max_logit_diff = std::max(max_logit_diff, std::fabs(h_vals_inc[i] - h_vals_ref[i]));
            }
            for (uint32_t b = 0u; b < B; ++b) {
                EXTENSA_ASSERT_MSG(h_arg_inc[b] == h_arg_ref[b], "lo2-inc argmax ID mismatch vs full unscreened Q6!");
            }
            EXTENSA_ASSERT_MSG(max_logit_diff == 0.0f, "lo2-inc top-40 logit diff != 0 vs full unscreened Q6!");

            // Adversarial uniform-row overflow stress test (forces n_union == R > max_inc_surv -> exercises overflow-safe fallback!)
            {
                constexpr uint32_t R_ADV = 512u;
                std::vector<uint16_t> h_u(static_cast<size_t>(R_ADV) * K, f32_to_bf16(0.05f));
                for (uint32_t j = 0u; j < TOPK; ++j) {
                    h_u[static_cast<size_t>(R_ADV - 1u - j) * K] = f32_to_bf16(0.25f + 0.002f * static_cast<float>(j));
                }
                auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(h_u.size() * sizeof(uint16_t), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), h_u.size() * sizeof(uint16_t), err), err.c_str());
                ops::Q6Matrix w_adv{};
                w_adv.rows = R_ADV;
                w_adv.cols = K;
                w_adv.blocks = static_cast<uint8_t*>(arena.alloc(w_adv.data_bytes(), 256));
                w_adv.row_scales = static_cast<float*>(arena.alloc(w_adv.row_scale_bytes(), 256));
                EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_u_bf16, w_adv.blocks, w_adv.row_scales, R_ADV, K, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w_adv, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w_adv, d_x, B, TOPK, d_scr, d_ids_ref, d_vals_ref, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w_adv, d_x, B, TOPK, d_scr, d_ids_inc, d_vals_inc, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_ref.data(), d_ids_ref, h_ids_ref.size() * sizeof(int32_t), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_inc.data(), d_ids_inc, h_ids_inc.size() * sizeof(int32_t), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_vals_ref.data(), d_vals_ref, h_vals_ref.size() * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_vals_inc.data(), d_vals_inc, h_vals_inc.size() * sizeof(float), err), err.c_str());
                for (size_t i = 0; i < B * TOPK; ++i) {
                    EXTENSA_ASSERT_MSG(h_ids_inc[i] == h_ids_ref[i], "lo2-inc adversarial overflow top-40 ID mismatch!");
                    EXTENSA_ASSERT_MSG(std::fabs(h_vals_inc[i] - h_vals_ref[i]) < 1e-4f, "lo2-inc adversarial overflow logit diff!");
                }
                ops::q6_unregister_bitplane(w_adv.blocks);
            }

            const double us_inc = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w_q6, d_x, B, TOPK, d_scr, d_ids_inc, d_vals_inc, stream, err), err.c_str());
            }, 3, 20);
            ops::lmhead_lo2_inc_set_override(0);
            const double us_leg = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_screened_topk_batch(w_q6, d_x, B, TOPK, d_scr, d_ids_inc, d_vals_inc, stream, err), err.c_str());
            }, 3, 20);
            const double us_full = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(w_q6, d_x, B, TOPK, d_scr, d_ids_ref, d_vals_ref, stream, err), err.c_str());
            }, 3, 20);
            ops::lmhead_lo2_inc_set_override(1);
            ops::q6_unregister_bitplane(w_q6.blocks);
            std::printf("[PASS] phase2_lmhead_lo2inc_topk40 (R=%u B=%u surv=%u max_logit_diff=%.2e | lo2_inc=%.1f us vs legacy=%.1f us vs unscreened=%.1f us)\n",
                        R, B, h_surv, max_logit_diff, us_inc, us_leg, us_full);
        }

        // 3. 52-CTA native QMMA.SF decode hc_up + mixed_f16 parity & timing
        {
            constexpr uint32_t B = 8u;
            constexpr uint32_t H = 2048u;
            constexpr uint32_t HC = 4u;
            constexpr uint32_t LO = 256u;
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(64ull * 1024ull * 1024ull, err), err.c_str());

            std::vector<uint16_t> h_down(LO * H * HC), h_up(H * HC * LO), h_inj(HC * H * HC);
            std::vector<float> h_xn(B * H * HC);
            fill_bf16(h_down, 0x101u, 0.06f);
            fill_bf16(h_up, 0x202u, 0.06f);
            fill_bf16(h_inj, 0x303u, 0.05f);
            fill_f32(h_xn, 0x404u, 0.8f);

            auto* d_down_bf16 = static_cast<uint16_t*>(arena.alloc(h_down.size() * sizeof(uint16_t), 256));
            auto* d_up_bf16 = static_cast<uint16_t*>(arena.alloc(h_up.size() * sizeof(uint16_t), 256));
            auto* d_inj_bf16 = static_cast<uint16_t*>(arena.alloc(h_inj.size() * sizeof(uint16_t), 256));
            auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_down_bf16, h_down.data(), h_down.size() * sizeof(uint16_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_up_bf16, h_up.data(), h_up.size() * sizeof(uint16_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_bf16, h_inj.data(), h_inj.size() * sizeof(uint16_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

            ops::Q6Matrix down_q6{};
            down_q6.rows = LO; down_q6.cols = H * HC;
            down_q6.blocks = static_cast<uint8_t*>(arena.alloc(down_q6.data_bytes(), 256));
            down_q6.row_scales = static_cast<float*>(arena.alloc(down_q6.row_scale_bytes(), 256));
            EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_down_bf16, down_q6.blocks, down_q6.row_scales, LO, H * HC, err), err.c_str());

            ops::Fp8Matrix up_fp8{};
            up_fp8.rows = H * HC; up_fp8.cols = LO;
            up_fp8.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(up_fp8.rows) * up_fp8.cols, 256));
            up_fp8.row_scales = static_cast<float*>(arena.alloc(up_fp8.rows * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_up_bf16, up_fp8.data, up_fp8.row_scales, up_fp8.rows, up_fp8.cols, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            auto* d_partial = static_cast<float*>(arena.alloc(4u * B * LO * sizeof(float), 256));
            auto* d_mix_sf = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
            auto* d_mix_f16 = static_cast<uint16_t*>(arena.alloc(B * H * sizeof(uint16_t), 256));
            auto* d_mix_leg = static_cast<float*>(arena.alloc(B * H * sizeof(float), 256));
            auto* d_inj_sf = static_cast<float*>(arena.alloc(B * HC * sizeof(float), 256));
            auto* d_inj_leg = static_cast<float*>(arena.alloc(B * HC * sizeof(float), 256));

            ops::hc_up_fp8tc_set_override(1);
            ops::stream_hints_set_override(1);
            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix_sf, B, stream, err, d_inj_bf16, d_inj_sf, d_mix_f16), err.c_str());
            ops::hc_up_fp8tc_set_override(0);
            ops::pdl_v2_set_override(0);
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix_leg, B, stream, err, d_inj_bf16, d_inj_leg), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> h_msf(B * H), h_mleg(B * H), h_isf(B * HC), h_ileg(B * HC);
            std::vector<uint16_t> h_mf16(B * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_msf.data(), d_mix_sf, h_msf.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mleg.data(), d_mix_leg, h_mleg.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_isf.data(), d_inj_sf, h_isf.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ileg.data(), d_inj_leg, h_ileg.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mf16.data(), d_mix_f16, h_mf16.size() * sizeof(uint16_t), err), err.c_str());

            float max_mix_diff = 0.0f, max_inj_diff = 0.0f;
            for (size_t i = 0; i < h_msf.size(); ++i) max_mix_diff = std::max(max_mix_diff, std::fabs(h_msf[i] - h_mleg[i]));
            for (size_t i = 0; i < h_isf.size(); ++i) max_inj_diff = std::max(max_inj_diff, std::fabs(h_isf[i] - h_ileg[i]));
            EXTENSA_ASSERT_MSG(max_mix_diff < 5e-4f, "52-CTA QMMA.SF hc_up diff too large vs FP16-TC!");
            EXTENSA_ASSERT_MSG(max_inj_diff < 1e-6f, "hc_down block_inject diff too large!");

            ops::hc_up_fp8tc_set_override(1);
            ops::pdl_v2_set_override(1);
            const double us_sf = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix_sf, B, stream, err, d_inj_bf16, d_inj_sf, d_mix_f16), err.c_str());
            }, 5, 40);
            ops::hc_up_fp8tc_set_override(0);
            ops::pdl_v2_set_override(0);
            const double us_leg = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix_leg, B, stream, err, d_inj_bf16, d_inj_leg), err.c_str());
            }, 5, 40);
            std::printf("[PASS] phase2_hc_up_52cta_qmmsf (max_mix_diff=%.2e max_inj_diff=%.2e | 52cta_sf+pdl=%.1f us vs 64cta_f16=%.1f us)\n",
                        max_mix_diff, max_inj_diff, us_sf, us_leg);
        }

        // 4. Fused GDN & QSA Input GEMVs + uint4 Shared Expert + PDL v2 Coherence Stress (20 seeds!)
        {
            constexpr uint32_t B = 8u;
            constexpr uint32_t K = 2048u;
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(160ull * 1024ull * 1024ull, err), err.c_str());

            auto make_q6 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> ops::Q6Matrix {
                std::vector<uint16_t> hw(static_cast<size_t>(rows) * cols);
                fill_bf16(hw, seed, 0.06f);
                auto* dw = static_cast<uint16_t*>(arena.alloc(hw.size() * sizeof(uint16_t), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(dw, hw.data(), hw.size() * sizeof(uint16_t), err), err.c_str());
                ops::Q6Matrix m{};
                m.rows = rows; m.cols = cols;
                m.blocks = static_cast<uint8_t*>(arena.alloc(m.data_bytes(), 256));
                m.row_scales = static_cast<float*>(arena.alloc(m.row_scale_bytes(), 256));
                EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(dw, m.blocks, m.row_scales, rows, cols, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return m;
            };
            auto make_nvfp4 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> ops::Nvfp4Matrix {
                std::vector<uint16_t> hw(static_cast<size_t>(rows) * cols);
                fill_bf16(hw, seed, 0.06f);
                auto* dw = static_cast<uint16_t*>(arena.alloc(hw.size() * sizeof(uint16_t), 256));
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(dw, hw.data(), hw.size() * sizeof(uint16_t), err), err.c_str());
                ops::Nvfp4Matrix m{};
                m.rows = rows; m.cols = cols;
                m.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * (cols >> 1), 256));
                m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(rows) * (cols >> 4), 256));
                m.row_scales = static_cast<float*>(arena.alloc(rows * sizeof(float), 256));
                EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(dw, m.data, m.group_scales, m.row_scales, rows, cols, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return m;
            };

            const ops::Q6Matrix w_qkv = make_q6(8192u, K, 0x1101u);
            const ops::Q6Matrix w_z   = make_q6(4096u, K, 0x1102u);
            const ops::Q6Matrix w_k   = make_q6(512u, K, 0x1103u);
            const ops::Q6Matrix w_v   = make_q6(512u, K, 0x1104u);
            const ops::Q6Matrix w_idx = make_q6(640u, K, 0x1105u);
            std::vector<uint16_t> h_wa(32u * K), h_wb(32u * K), h_sg(K);
            fill_bf16(h_wa, 0x1106u, 0.06f);
            fill_bf16(h_wb, 0x1107u, 0.06f);
            fill_bf16(h_sg, 0x1108u, 0.05f);
            auto* d_wa = static_cast<uint16_t*>(arena.alloc(h_wa.size() * sizeof(uint16_t), 256));
            auto* d_wb = static_cast<uint16_t*>(arena.alloc(h_wb.size() * sizeof(uint16_t), 256));
            auto* d_sg = static_cast<uint16_t*>(arena.alloc(h_sg.size() * sizeof(uint16_t), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_wb, h_wb.data(), h_wb.size() * sizeof(uint16_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_sg, h_sg.data(), h_sg.size() * sizeof(uint16_t), stream, err), err.c_str());

            std::vector<float> h_x(B * K);
            fill_f32(h_x, 0x1109u, 0.9f);
            auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * sizeof(float), 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(B * K * sizeof(uint16_t), 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());

            // Pre-convert d_x -> d_xf16 via shared_expert_fused_nvfp4_batch tail CTA (exact same clamping!)
            const ops::Nvfp4Matrix sh_gate = make_nvfp4(512u, K, 0x1201u);
            const ops::Nvfp4Matrix sh_up   = make_nvfp4(512u, K, 0x1202u);
            const ops::Nvfp4Matrix sh_down = make_nvfp4(K, 512u, 0x1203u);
            auto* d_sh_inter = static_cast<uint16_t*>(arena.alloc(B * 512u * sizeof(uint16_t), 256));
            auto* d_sh_out_new = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_out_old = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_out_xf = static_cast<float*>(arena.alloc(B * K * sizeof(float), 256));
            auto* d_sh_gsc = static_cast<float*>(arena.alloc(B * sizeof(float), 256));

            ops::stream_hints_set_override(1);
            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_new, d_sh_gsc, B, stream, err, true, false), err.c_str());
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_xf, d_sh_gsc, B, stream, err, true, true), err.c_str());
            ops::stream_hints_set_override(0);
            ops::pdl_v2_set_override(0);
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_old, d_sh_gsc, B, stream, err, true, false), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_sh_new(B * K), h_sh_old(B * K), h_sh_xf(B * K);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_new.data(), d_sh_out_new, h_sh_new.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_old.data(), d_sh_out_old, h_sh_old.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sh_xf.data(), d_sh_out_xf, h_sh_xf.size() * sizeof(float), err), err.c_str());
            float max_sh_diff = 0.0f, max_sh_xf_diff = 0.0f;
            for (size_t i = 0; i < h_sh_new.size(); ++i) {
                max_sh_diff = std::max(max_sh_diff, std::fabs(h_sh_new[i] - h_sh_old[i]));
                max_sh_xf_diff = std::max(max_sh_xf_diff, std::fabs(h_sh_new[i] - h_sh_xf[i]));
            }
            EXTENSA_ASSERT_MSG(max_sh_diff == 0.0f, "uint4 shared_expert stream_hints/pdl_v2 must be bit-exact!");
            EXTENSA_ASSERT_MSG(max_sh_xf_diff == 0.0f, "uint4 shared_expert x_f16_ready must be bit-exact!");

            // Fused GDN & QSA parity vs separate calls
            auto* d_yqkv_f = static_cast<float*>(arena.alloc(B * 8192u * sizeof(float), 256));
            auto* d_yz_f   = static_cast<float*>(arena.alloc(B * 4096u * sizeof(float), 256));
            auto* d_ya_f   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yb_f   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yqkv_s = static_cast<float*>(arena.alloc(B * 8192u * sizeof(float), 256));
            auto* d_yz_s   = static_cast<float*>(arena.alloc(B * 4096u * sizeof(float), 256));
            auto* d_ya_s   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));
            auto* d_yb_s   = static_cast<float*>(arena.alloc(B * 32u * sizeof(float), 256));

            auto* d_yk_f   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yv_f   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yidx_f = static_cast<float*>(arena.alloc(B * 640u * sizeof(float), 256));
            auto* d_yk_s   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yv_s   = static_cast<float*>(arena.alloc(B * 512u * sizeof(float), 256));
            auto* d_yidx_s = static_cast<float*>(arena.alloc(B * 640u * sizeof(float), 256));

            ops::q6_fuse_inputs_set_override(1);
            ops::stream_hints_set_override(1);
            ops::pdl_v2_set_override(1);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_f, d_yz_f, d_ya_f, d_yb_f, B, stream, err, d_xf16), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err, d_xf16), err.c_str());
            ops::q6_fuse_inputs_set_override(0);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_s, d_yz_s, d_ya_s, d_yb_s, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            auto max_diff_dev = [&](const float* a, const float* b, size_t n) -> float {
                std::vector<float> ha(n), hb(n);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha.data(), a, n * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb.data(), b, n * sizeof(float), err), err.c_str());
                float m = 0.0f;
                for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(ha[i] - hb[i]));
                return m;
            };
            const float diff_gdn = std::max(
                std::max(max_diff_dev(d_yqkv_f, d_yqkv_s, B * 8192u),
                         max_diff_dev(d_yz_f, d_yz_s, B * 4096u)),
                std::max(max_diff_dev(d_ya_f, d_ya_s, B * 32u),
                         max_diff_dev(d_yb_f, d_yb_s, B * 32u)));
            const float diff_qsa = std::max(
                std::max(max_diff_dev(d_yk_f, d_yk_s, B * 512u),
                         max_diff_dev(d_yv_f, d_yv_s, B * 512u)),
                max_diff_dev(d_yidx_f, d_yidx_s, B * 640u));
            EXTENSA_ASSERT_MSG(diff_gdn < 1e-5f, "Fused GDN input GEMV mismatch vs separate!");
            EXTENSA_ASSERT_MSG(diff_qsa < 1e-5f, "Fused QSA input GEMV mismatch vs separate!");

            ops::q6_fuse_inputs_set_override(1);
            ops::stream_hints_set_override(0);
            ops::pdl_v2_set_override(1);
            const double us_gdn_f = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_f, d_yz_f, d_ya_f, d_yb_f, B, stream, err, d_xf16), err.c_str());
            }, 5, 40);
            const double us_qsa_f = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err, d_xf16), err.c_str());
            }, 5, 40);
            ops::q6_fuse_inputs_set_override(0);
            ops::stream_hints_set_override(0);
            ops::pdl_v2_set_override(0);
            const double us_gdn_s = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_gdn_inputs_fused(w_qkv, w_z, d_wa, d_wb, 32u, d_x, d_yqkv_s, d_yz_s, d_ya_s, d_yb_s, B, stream, err), err.c_str());
            }, 5, 40);
            const double us_qsa_s = time_us([&]() {
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_x, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
            }, 5, 40);

            // PDL v2 coherence stress: 20 back-to-back producer->consumer iterations on mutated activations
            float max_pdl_coh_diff = 0.0f;
            for (uint32_t iter = 0u; iter < 20u; ++iter) {
                fill_f32(h_x, 0x7700u + iter * 31u, 1.0f);
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());
                ops::stream_hints_set_override(1);
                ops::pdl_v2_set_override(1);
                ops::q6_fuse_inputs_set_override(1);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_new, d_sh_gsc, B, stream, err, true, false), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_sh_out_new, d_yqkv_f, d_yk_f, d_yv_f, d_yidx_f, B, stream, err), err.c_str());

                ops::stream_hints_set_override(0);
                ops::pdl_v2_set_override(0);
                ops::q6_fuse_inputs_set_override(0);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_nvfp4_batch(sh_gate, sh_up, sh_down, d_sg, d_x, d_xf16, d_sh_inter, d_sh_out_old, d_sh_gsc, B, stream, err, true, false), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_q6_qsa_inputs_fused(w_qkv, w_k, w_v, w_idx, d_sh_out_old, d_yqkv_s, d_yk_s, d_yv_s, d_yidx_s, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                max_pdl_coh_diff = std::max(max_pdl_coh_diff, max_diff_dev(d_yqkv_f, d_yqkv_s, B * 8192u));
            }
            EXTENSA_ASSERT_MSG(max_pdl_coh_diff == 0.0f, "PDL v2 coherent producer->consumer chain diff != 0!");
            std::printf("[PASS] phase2_fused_gdn_qsa_shared_pdl_coh (gdn_diff=%.2e qsa_diff=%.2e sh_diff=%.1e pdl20_diff=%.1e | gdn=%.1f vs %.1f us, qsa=%.1f vs %.1f us)\n",
                        diff_gdn, diff_qsa, max_sh_diff, max_pdl_coh_diff, us_gdn_f, us_gdn_s, us_qsa_f, us_qsa_s);
        }
    }

    cuda_stream_destroy(stream);
    extensa::test_prefill_moe::run_all_prefill_moe_tests();
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
