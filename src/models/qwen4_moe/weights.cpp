#include "extensa/ops/gemv.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace extensa::models::qwen4_moe {

bool PleTableStore::fetch_rows(const uint64_t* global_row_ids, size_t count, uint8_t* dst_fp8, std::string& err) {
    if (count == 0) return true;
    std::vector<IoReadReq> reqs(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t gid = global_row_ids[i];
        EXTENSA_ASSERT_MSG(gid < total_rows, "PLE global row index out of bounds");
        const uint32_t shard_idx = static_cast<uint32_t>(gid / rows_per_shard);
        EXTENSA_ASSERT(shard_idx < Qwen4A3BShape::kPleNumShards);
        const uint64_t local_row = gid - static_cast<uint64_t>(shard_idx) * rows_per_shard;
        const auto& sl = shards[shard_idx];
        EXTENSA_ASSERT(local_row < sl.rows);
        reqs[i].file_index = sl.io_file_index;
        reqs[i].file_offset = sl.file_offset + local_row * Qwen4A3BShape::kPleRowDim;
        reqs[i].nbytes = Qwen4A3BShape::kPleRowDim;
        reqs[i].dst = dst_fp8 + i * Qwen4A3BShape::kPleRowDim;
    }
    return io.read_batch(reqs.data(), reqs.size(), err);
}

namespace {

// Opt-in (EXTENSA_LOCK_TAIL=1): keep the pageable expert-arena tail in the working set, see
// PinnedArena::lock_pageable_tail.
void lock_expert_tail(PinnedArena& arena) {
    if (!arena.is_partially_pinned()) return;  // fully pinned (no tail) or not pinned at all (not a tail)
    std::string msg;
    (void) arena.lock_pageable_tail(msg);
    if (!msg.empty()) std::fprintf(stderr, "[extensa] expert arena tail lock: %s\n", msg.c_str());
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

enum class F32Transform { Identity, AddOne, NegExp };

bool fast_load_enabled() {
    if (const char* env = std::getenv("EXTENSA_FAST_LOAD")) {
        return std::atoi(env) != 0;
    }
    return true;
}

bool load_profile_enabled() {
    const char* env = std::getenv("EXTENSA_LOAD_PROFILE");
    return env != nullptr && std::atoi(env) != 0;
}

struct ExpertCopyOp {
    uint64_t file_off;
    uint64_t dst_off;
    uint32_t nbytes;
};

struct Sc6ScaleCopyOp {
    uint64_t file_off;
    uint32_t gid;      // [0 .. kTotalExperts - 1]
    uint32_t nbytes;   // raw 8-bit scale tensor size (65,536 B)
    uint8_t kind;      // 0 = gate, 1 = up, 2 = down
};

struct Sc6PackAccum {
    std::vector<ops::Sc6ScanResult> scans;  // [kTotalExperts * 3]
    std::mutex mu;
    std::unordered_map<uint32_t, std::array<std::vector<uint8_t>, 3>> outlier_raw;

    void reset(uint32_t total_experts) {
        scans.assign(static_cast<size_t>(total_experts) * 3u, ops::Sc6ScanResult{});
        std::lock_guard<std::mutex> lk(mu);
        outlier_raw.clear();
    }
};

// Collect SC6-mode expert copy ops: non-scale tensors go straight to their SC6 slot offsets,
// while the 3 scale tensors per expert are recorded in `scale_ops_by_shard` for on-the-fly 6-bit packing.
bool collect_sc6_expert_ops(const SafeTensorsArchive& ar,
                            std::vector<std::vector<ExpertCopyOp>>& direct_ops_by_shard,
                            std::vector<std::vector<Sc6ScaleCopyOp>>& scale_ops_by_shard,
                            std::string& err) {
    using S = Qwen4A3BShape;
    const size_t n_shards = ar.shards().size();
    direct_ops_by_shard.assign(n_shards, {});
    scale_ops_by_shard.assign(n_shards, {});
    for (auto& v : direct_ops_by_shard) v.reserve(18432);
    for (auto& v : scale_ops_by_shard) v.reserve(6144);

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lprefix = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            const uint32_t gid = l * S::kNumExperts + e;
            const uint64_t slot_off = static_cast<uint64_t>(gid) * S::kSc6ExpertSlotBytes;
            const std::string ep = lprefix + std::to_string(e);
            auto enqueue_direct = [&](const std::string& suf, uint64_t rel_dst, uint64_t expected_b) -> bool {
                const TensorInfo* info = ar.find(ep + suf);
                if (!info || info->nbytes != expected_b) {
                    err = "missing/bad expert tensor " + ep + suf;
                    return false;
                }
                direct_ops_by_shard[info->shard_index].push_back(
                    ExpertCopyOp{info->file_offset, slot_off + rel_dst, static_cast<uint32_t>(expected_b)});
                return true;
            };
            auto enqueue_scale = [&](const std::string& suf, uint8_t kind, uint64_t expected_b) -> bool {
                const TensorInfo* info = ar.find(ep + suf);
                if (!info || info->nbytes != expected_b) {
                    err = "missing/bad expert tensor " + ep + suf;
                    return false;
                }
                scale_ops_by_shard[info->shard_index].push_back(
                    Sc6ScaleCopyOp{info->file_offset, gid, static_cast<uint32_t>(expected_b), kind});
                return true;
            };
            if (!enqueue_direct(".gate_proj.weight", S::kSc6GateDataOff, S::kGateDataBytes)) return false;
            if (!enqueue_scale(".gate_proj.weight_scale", 0u, S::kGateScaleBytes)) return false;
            if (!enqueue_direct(".up_proj.weight", S::kSc6UpDataOff, S::kUpDataBytes)) return false;
            if (!enqueue_scale(".up_proj.weight_scale", 1u, S::kUpScaleBytes)) return false;
            if (!enqueue_direct(".down_proj.weight", S::kSc6DownDataOff, S::kDownDataBytes)) return false;
            if (!enqueue_scale(".down_proj.weight_scale", 2u, S::kDownScaleBytes)) return false;
            if (!enqueue_direct(".gate_proj.input_scale", S::kSc6MetaOff + offsetof(ExpertMeta, gate_input_scale), sizeof(float))) return false;
            if (!enqueue_direct(".gate_proj.weight_scale_2", S::kSc6MetaOff + offsetof(ExpertMeta, gate_weight_scale2), sizeof(float))) return false;
            if (!enqueue_direct(".up_proj.input_scale", S::kSc6MetaOff + offsetof(ExpertMeta, up_input_scale), sizeof(float))) return false;
            if (!enqueue_direct(".up_proj.weight_scale_2", S::kSc6MetaOff + offsetof(ExpertMeta, up_weight_scale2), sizeof(float))) return false;
            if (!enqueue_direct(".down_proj.input_scale", S::kSc6MetaOff + offsetof(ExpertMeta, down_input_scale), sizeof(float))) return false;
            if (!enqueue_direct(".down_proj.weight_scale_2", S::kSc6MetaOff + offsetof(ExpertMeta, down_weight_scale2), sizeof(float))) return false;
        }
    }
    for (auto& v : direct_ops_by_shard) {
        std::sort(v.begin(), v.end(), [](const ExpertCopyOp& a, const ExpertCopyOp& b) {
            return a.file_off < b.file_off;
        });
    }
    for (auto& v : scale_ops_by_shard) {
        std::sort(v.begin(), v.end(), [](const Sc6ScaleCopyOp& a, const Sc6ScaleCopyOp& b) {
            return a.file_off < b.file_off;
        });
    }
    return true;
}

void pack_sc6_scale_ops_parallel(const std::vector<Sc6ScaleCopyOp>& ops,
                                 const uint8_t* raw_buf,
                                 const std::vector<uint64_t>* raw_offs,
                                 uint8_t* exp_base,
                                 Sc6PackAccum& accum,
                                 uint32_t num_threads) {
    using S = Qwen4A3BShape;
    if (ops.empty()) return;
    static constexpr uint64_t kRelScaleOff[3] = {S::kSc6GateScaleOff, S::kSc6UpScaleOff, S::kSc6DownScaleOff};
    const uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1u, num_threads), static_cast<uint32_t>(ops.size()));
    auto worker = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const auto& op = ops[i];
            const uint8_t* src = raw_offs ? (raw_buf + (*raw_offs)[i]) : (raw_buf + op.file_off);
            const ops::Sc6ScanResult res = ops::sc6_scan_scales(src, op.nbytes);
            accum.scans[static_cast<size_t>(op.gid) * 3u + op.kind] = res;
            if (res.fits_sc6) {
                uint8_t* dst = exp_base + static_cast<uint64_t>(op.gid) * S::kSc6ExpertSlotBytes + kRelScaleOff[op.kind];
                ops::sc6_pack_scales(src, op.nbytes, res.min_val, dst);
            } else {
                std::vector<uint8_t> copy(src, src + op.nbytes);
                std::lock_guard<std::mutex> lk(accum.mu);
                accum.outlier_raw[op.gid][op.kind] = std::move(copy);
            }
        }
    };
    if (nt <= 1u) {
        worker(0u, ops.size());
    } else {
        std::vector<std::thread> ts;
        ts.reserve(nt - 1u);
        for (uint32_t t = 1u; t < nt; ++t) {
            const size_t i0 = (ops.size() * t) / nt;
            const size_t i1 = (ops.size() * (t + 1u)) / nt;
            ts.emplace_back(worker, i0, i1);
        }
        worker(0u, ops.size() / nt);
        for (auto& th : ts) th.join();
    }
}

void finalize_sc6_metadata(uint8_t* exp_base,
                           Sc6PackAccum& accum,
                           std::vector<uint8_t>& expert_cpu_only,
                           std::vector<std::unique_ptr<uint8_t[]>>& outlier_scales,
                           uint32_t& out_outlier_count) {
    using S = Qwen4A3BShape;
    expert_cpu_only.assign(S::kTotalExperts, 0u);
    outlier_scales.clear();
    out_outlier_count = 0u;
    static constexpr uint64_t kRelScaleOff[3] = {S::kSc6GateScaleOff, S::kSc6UpScaleOff, S::kSc6DownScaleOff};
    static constexpr uint64_t kRawScaleBytes[3] = {S::kGateScaleBytes, S::kUpScaleBytes, S::kDownScaleBytes};
    const uint64_t total_u8_scales = S::kGateScaleBytes + S::kUpScaleBytes + S::kDownScaleBytes;

    for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
        uint8_t* slot = exp_base + static_cast<uint64_t>(gid) * S::kSc6ExpertSlotBytes;
        auto* meta = reinterpret_cast<ExpertMeta*>(slot + S::kSc6MetaOff);
        std::memset(meta->pad, 0, sizeof(meta->pad));

        const ops::Sc6ScanResult& sg = accum.scans[static_cast<size_t>(gid) * 3u + 0u];
        const ops::Sc6ScanResult& su = accum.scans[static_cast<size_t>(gid) * 3u + 1u];
        const ops::Sc6ScanResult& sd = accum.scans[static_cast<size_t>(gid) * 3u + 2u];

        if (sg.fits_sc6 && su.fits_sc6 && sd.fits_sc6) {
            uint32_t flags = ops::kExpertScaleFlagsMagic | ops::kExpertScalePackedSc6;
            if (sg.all_normal) flags |= ops::kExpertScaleFastGate;
            if (su.all_normal) flags |= ops::kExpertScaleFastUp;
            if (sd.all_normal) flags |= ops::kExpertScaleFastDown;
            meta->pad[0] = flags;
            meta->pad[1] = static_cast<uint32_t>(sg.min_val)
                         | (static_cast<uint32_t>(su.min_val) << 8)
                         | (static_cast<uint32_t>(sd.min_val) << 16)
                         | ops::kExpertSc6BasesTag;
        } else {
            // Rare outlier expert (span > 63 on at least one tensor, ~5 of 10,240 experts):
            // materialize lossless raw 8-bit [gate, up, down] side table and mark CPU-only so
            // GPU VRAM slots stay 100% uniform fixed-stride SC6 with 0.0000 KLD!
            auto buf = std::make_unique<uint8_t[]>(static_cast<size_t>(total_u8_scales));
            uint64_t dst_off = 0ull;
            const auto it = accum.outlier_raw.find(gid);
            for (uint32_t k = 0; k < 3u; ++k) {
                const ops::Sc6ScanResult& sc = accum.scans[static_cast<size_t>(gid) * 3u + k];
                if (sc.fits_sc6) {
                    ops::sc6_unpack_scales(slot + kRelScaleOff[k], static_cast<size_t>(kRawScaleBytes[k]),
                                           sc.min_val, buf.get() + dst_off);
                } else if (it != accum.outlier_raw.end() && it->second[k].size() == kRawScaleBytes[k]) {
                    std::memcpy(buf.get() + dst_off, it->second[k].data(), static_cast<size_t>(kRawScaleBytes[k]));
                } else {
                    std::memset(buf.get() + dst_off, 0, static_cast<size_t>(kRawScaleBytes[k]));
                }
                dst_off += kRawScaleBytes[k];
            }
            ops::stamp_expert_sc6_outlier(slot, S::kSc6MetaOff, buf.get(),
                                          S::kGateScaleBytes, S::kUpScaleBytes, S::kDownScaleBytes);
            expert_cpu_only[gid] = 1u;
            ++out_outlier_count;
            outlier_scales.push_back(std::move(buf));
        }
    }
}

// Double-buffered pinned host staging for fast stream-ordered H2D dense weight uploads.
// Falls back cleanly to synchronous cuda_copy_h2d if pinned allocation is unavailable.
struct PinnedH2DStager {
    static constexpr uint64_t kChunkBytes = 16ull << 20;
    void* h_pin[2]{nullptr, nullptr};
    void* ev[2]{nullptr, nullptr};
    bool ev_pending[2]{false, false};
    int cur{0};
    bool ready{false};

    ~PinnedH2DStager() { release(); }

    void init() {
        release();
        std::string ignore_err;
        for (int i = 0; i < 2; ++i) {
            if (!cuda_alloc_pinned_small(h_pin[i], kChunkBytes, ignore_err) ||
                !cuda_event_create_disable_timing(ev[i], ignore_err)) {
                release();
                return;
            }
        }
        ready = true;
    }

    bool copy_h2d(void* dst_dev, const void* src_host, uint64_t nbytes, std::string& err) {
        if (nbytes == 0) return true;
        if (!ready) {
            return cuda_copy_h2d(dst_dev, src_host, nbytes, err);
        }
        const auto* src = static_cast<const uint8_t*>(src_host);
        auto* dst = static_cast<uint8_t*>(dst_dev);
        uint64_t off = 0;
        while (off < nbytes) {
            const uint64_t chunk = std::min<uint64_t>(kChunkBytes, nbytes - off);
            const int b = cur;
            cur ^= 1;
            if (ev_pending[b]) {
                if (!cuda_event_sync(ev[b], err)) return false;
                ev_pending[b] = false;
            }
            std::memcpy(h_pin[b], src + off, static_cast<size_t>(chunk));
            if (!cuda_copy_h2d_async(dst + off, h_pin[b], chunk, /*stream=*/nullptr, err)) {
                return false;
            }
            if (!cuda_event_record(ev[b], /*stream=*/nullptr, err)) return false;
            ev_pending[b] = true;
            off += chunk;
        }
        return true;
    }

    void release() {
        std::string ignore_err;
        for (int i = 0; i < 2; ++i) {
            if (ev_pending[i] && ev[i]) {
                (void) cuda_event_sync(ev[i], ignore_err);
            }
            ev_pending[i] = false;
            if (ev[i]) {
                cuda_event_destroy(ev[i]);
                ev[i] = nullptr;
            }
            if (h_pin[i]) {
                cuda_free_pinned_small(h_pin[i]);
                h_pin[i] = nullptr;
            }
        }
        cur = 0;
        ready = false;
    }
};

struct StagingUploader {
    SafeTensorsArchive& ar;
    VramArena& vram;
    VramArena& staging;
    bool dense_bf16{false};
    LoraAdapter* lora{nullptr};
    PinnedH2DStager* stager{nullptr};

    bool h2d(void* dst_dev, const void* src_host, uint64_t nbytes, std::string& err) {
        return stager ? stager->copy_h2d(dst_dev, src_host, nbytes, err)
                      : cuda_copy_h2d(dst_dev, src_host, nbytes, err);
    }

    bool maybe_merge_lora(uint16_t* d_bf16,
                          const std::string& tensor_name,
                          uint32_t rows,
                          uint32_t cols,
                          std::string& err) {
        if (lora == nullptr || !lora->is_loaded()) return true;
        return lora->maybe_merge_gpu(d_bf16, tensor_name, rows, cols, staging, /*stream=*/nullptr, err);
    }

    bool load_bf16_raw(const std::string& name, uint16_t*& out_dev, std::string& err,
                       const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16) {
            err = "expected BF16 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        out_dev = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
        if (!h2d(out_dev, ptr, t->nbytes, err)) return false;
        if (lora != nullptr && lora->is_loaded() && t->shape.size() == 2) {
            staging.reset();
            if (!maybe_merge_lora(out_dev, name, static_cast<uint32_t>(t->shape[0]),
                                  static_cast<uint32_t>(t->shape[1]), err)) {
                return false;
            }
        }
        return true;
    }

    bool load_f32_vec(const std::string& name, F32Transform xform, float*& out_dev, std::string& err,
                      const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 && t->dtype != DType::F32) {
            err = "expected BF16/F32 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        const size_t n = static_cast<size_t>(t->numel());
        const uint64_t expected_bytes = static_cast<uint64_t>(n) * (t->dtype == DType::BF16 ? 2ull : sizeof(float));
        if (t->nbytes != expected_bytes) {
            err = "tensor byte size mismatch for " + name;
            return false;
        }
        std::vector<float> host(n);
        if (t->dtype == DType::BF16) {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < n; ++i) host[i] = bf16_bits_to_f32(src[i]);
        } else {
            std::memcpy(host.data(), ptr, n * sizeof(float));
        }
        if (xform == F32Transform::AddOne) {
            for (size_t i = 0; i < n; ++i) host[i] += 1.0f;
        } else if (xform == F32Transform::NegExp) {
            for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(-std::exp(static_cast<double>(host[i])));
        }
        out_dev = static_cast<float*>(vram.alloc(n * sizeof(float), 256));
        return h2d(out_dev, host.data(), n * sizeof(float), err);
    }

    bool load_fp8_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                        ops::Fp8Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.nvfp4_gscales = nullptr;
        out.q6_256 = false;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.scale_bytes(), 256));
        return ops::quantize_bf16_to_fp8_rowwise(tmp_dev, out.data, out.row_scales, expected_rows, expected_cols, err);
    }

    bool load_mxfp8_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::MxFp8Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.nvfp4_rscales = nullptr;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.scales = static_cast<uint8_t*>(vram.alloc(out.scale_bytes(), 256));
        return ops::quantize_bf16_to_mxfp8_block32(tmp_dev, out.data, out.scales, expected_rows, expected_cols, err);
    }

    bool load_nvfp4_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::Nvfp4Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.group_scales = static_cast<uint8_t*>(vram.alloc(out.group_scale_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_nvfp4_46(tmp_dev, out.data, out.group_scales, out.row_scales,
                                              expected_rows, expected_cols, err);
    }

    bool load_q6_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                       ops::Q6Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.blocks = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_q6_32(tmp_dev, out.blocks, out.row_scales,
                                          expected_rows, expected_cols, err);
    }

    bool load_mxfp8_as_nvfp4(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                             ops::MxFp8Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        if (dense_bf16) {
            return load_mxfp8_quant(name, expected_rows, expected_cols, out, err, ptr_override);
        }
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.bf16_ref = nullptr;
        const uint64_t data_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 1);
        const uint64_t gs_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 4);
        const uint64_t rs_b = static_cast<uint64_t>(expected_rows) * sizeof(float);
        out.data = static_cast<uint8_t*>(vram.alloc(data_b, 256));
        out.scales = static_cast<uint8_t*>(vram.alloc(gs_b, 256));
        out.nvfp4_rscales = static_cast<float*>(vram.alloc(rs_b, 256));
        return ops::quantize_bf16_to_nvfp4_mse(tmp_dev, out.data, out.scales, out.nvfp4_rscales,
                                               expected_rows, expected_cols, err);
    }

    bool load_q6_as_nvfp4(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::Q6Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        if (dense_bf16) {
            return load_q6_quant(name, expected_rows, expected_cols, out, err, ptr_override);
        }
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.bf16_ref = nullptr;
        const uint64_t data_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 1);
        const uint64_t gs_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 4);
        const uint64_t rs_b = static_cast<uint64_t>(expected_rows) * sizeof(float);
        out.blocks = static_cast<uint8_t*>(vram.alloc(data_b, 256));
        out.nvfp4_gscales = static_cast<uint8_t*>(vram.alloc(gs_b, 256));
        out.row_scales = static_cast<float*>(vram.alloc(rs_b, 256));
        ops::q6_unregister_bitplane(out.blocks);
        return ops::quantize_bf16_to_nvfp4_mse(tmp_dev, out.blocks, out.nvfp4_gscales, out.row_scales,
                                               expected_rows, expected_cols, err);
    }

    bool load_fp8_as_nvfp4(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                           ops::Fp8Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        if (dense_bf16) {
            return load_fp8_quant(name, expected_rows, expected_cols, out, err, ptr_override);
        }
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.bf16_ref = nullptr;
        out.q6_256 = false;
        const uint64_t data_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 1);
        const uint64_t gs_b = static_cast<uint64_t>(expected_rows) * (expected_cols >> 4);
        const uint64_t rs_b = static_cast<uint64_t>(expected_rows) * sizeof(float);
        out.data = static_cast<uint8_t*>(vram.alloc(data_b, 256));
        out.nvfp4_gscales = static_cast<uint8_t*>(vram.alloc(gs_b, 256));
        out.row_scales = static_cast<float*>(vram.alloc(rs_b, 256));
        if (!ops::quantize_bf16_to_nvfp4_mse(tmp_dev, out.data, out.nvfp4_gscales, out.row_scales,
                                             expected_rows, expected_cols, err)) {
            return false;
        }
        ops::fp8_nvfp4_register(out);
        return true;
    }

    bool load_fp8_as_q6_256(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                            ops::Fp8Matrix& out, std::string& err, const uint8_t* ptr_override = nullptr) {
        if (dense_bf16) {
            return load_fp8_quant(name, expected_rows, expected_cols, out, err, ptr_override);
        }
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ptr_override ? ptr_override : ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.bf16_ref = nullptr;
        out.nvfp4_gscales = nullptr;
        out.q6_256 = true;
        out.data = static_cast<uint8_t*>(vram.alloc(out.q6_256_data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.scale_bytes(), 256));
        if (!ops::quantize_bf16_to_q6_256(tmp_dev, out.data, out.row_scales,
                                          expected_rows, expected_cols, err)) {
            return false;
        }
        ops::fp8_nvfp4_register(out);
        return true;
    }
};

enum class DenseKind : uint8_t { Q6, Q6Nvfp4, FP8, Fp8Nvfp4, Fp8Q6256, MXFP8, MxFp8Nvfp4, BF16Raw, F32Vec };

struct DenseLoadTask {
    DenseKind kind{DenseKind::Q6};
    F32Transform f32_xform{F32Transform::Identity};
    std::string name;
    const TensorInfo* info{nullptr};
    uint32_t rows{0};
    uint32_t cols{0};
    ops::Q6Matrix* dst_q6{nullptr};
    ops::Fp8Matrix* dst_fp8{nullptr};
    ops::MxFp8Matrix* dst_mxfp8{nullptr};
    uint16_t** dst_bf16{nullptr};
    float** dst_f32{nullptr};
};

void copy_expert_ops_parallel(const uint8_t* shard_base,
                              uint8_t* exp_base,
                              const std::vector<ExpertCopyOp>& ops,
                              uint32_t num_threads) {
    if (ops.empty()) return;
    constexpr size_t kChunkOps = 64;
    std::atomic<size_t> next_op{0};
    const uint32_t nt = std::min<uint32_t>(num_threads, static_cast<uint32_t>((ops.size() + kChunkOps - 1u) / kChunkOps));
    if (nt <= 1u) {
        for (const auto& op : ops) {
            std::memcpy(exp_base + op.dst_off, shard_base + op.file_off, op.nbytes);
        }
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t begin = next_op.fetch_add(kChunkOps, std::memory_order_relaxed);
                if (begin >= ops.size()) break;
                const size_t end = std::min(begin + kChunkOps, ops.size());
                for (size_t i = begin; i < end; ++i) {
                    const auto& op = ops[i];
                    std::memcpy(exp_base + op.dst_off, shard_base + op.file_off, op.nbytes);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

struct CopySpan {
    uint64_t file_off;
    uint8_t* dst;
    uint64_t nbytes;
};

struct RawAlignedBuf {
    uint8_t* ptr{nullptr};
    uint64_t cap{0};

    ~RawAlignedBuf() { release(); }

    bool ensure(uint64_t bytes) {
        if (bytes <= cap) return true;
        release();
        if (bytes == 0) return true;
        constexpr uint64_t kThp = 2ull << 20;
        const uint64_t align = (bytes >= (4ull << 20)) ? kThp : 4096ull;
        const uint64_t aligned = align_up(bytes, align);
#ifdef _WIN32
        ptr = static_cast<uint8_t*>(_aligned_malloc(static_cast<size_t>(aligned), static_cast<size_t>(align)));
#else
        void* p = nullptr;
        if (::posix_memalign(&p, static_cast<size_t>(align), static_cast<size_t>(aligned)) == 0) {
            ptr = static_cast<uint8_t*>(p);
        }
#endif
        if (!ptr) return false;
        if (align == kThp) {
            compat::advise_hugepage(ptr, aligned);
        }
        cap = aligned;
        return true;
    }

    void release() {
        if (ptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }
};

// High-throughput multi-threaded O_DIRECT shard reader (with automatic buffered pread / mmap fallback).
// Saturates PCIe Gen4 NVMe (~5.3 GB/s) with 0 OS page-cache bloat and handles arbitrary unaligned tensor offsets.
bool read_spans_parallel(SafeTensorsArchive& ar,
                         uint32_t shard_index,
                         bool allow_direct,
                         std::vector<CopySpan>& spans,
                         uint32_t num_threads,
                         std::string& err) {
    if (spans.empty()) return true;
    std::sort(spans.begin(), spans.end(), [](const CopySpan& a, const CopySpan& b) {
        return a.file_off < b.file_off;
    });

#ifdef _WIN32
    // Unbuffered (FILE_FLAG_NO_BUFFERING) 4 MiB reads into per-thread bounce buffers, then copy into the spans.
    // Unlike the mapped-file copy below, this leaves no ~17 GiB trail in the standby list, so a loaded box does
    // not page out other memory (or the engine's own arena) to make room for file cache during load.
    // EXTENSA_LOAD_DIRECT=0 (or --buffered-ple) restores the mapped copy.
    static const bool load_direct = []() {
        const char* e = std::getenv("EXTENSA_LOAD_DIRECT");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    if (allow_direct && load_direct) {
        const auto& shard = ar.shards()[shard_index];
        const uint64_t file_size = shard.file_size;
        constexpr uint64_t kAlign = 4096ull;
        constexpr uint64_t kChunk = 4ull << 20;
        constexpr uint64_t kMergeGap = 4ull << 20;
        std::vector<std::pair<uint64_t, uint64_t>> segs;
        {
            uint64_t cs = spans[0].file_off;
            uint64_t ce = spans[0].file_off + spans[0].nbytes;
            for (size_t i = 1; i < spans.size(); ++i) {
                const uint64_t ns = spans[i].file_off;
                const uint64_t ne = ns + spans[i].nbytes;
                if (ns <= ce + kMergeGap) {
                    if (ne > ce) ce = ne;
                } else {
                    segs.emplace_back(cs, ce);
                    cs = ns;
                    ce = ne;
                }
            }
            segs.emplace_back(cs, ce);
        }
        struct ChunkJob {
            uint64_t off;
            uint64_t len;
            size_t first_span;
        };
        std::vector<ChunkJob> jobs;
        size_t si = 0;
        for (const auto& [ss, se] : segs) {
            const uint64_t as = ss & ~(kAlign - 1ull);
            const uint64_t ae = std::min(file_size, align_up(se, kAlign));
            for (uint64_t off = as; off < ae; off += kChunk) {
                const uint64_t len = std::min(kChunk, ae - off);
                while (si < spans.size() && spans[si].file_off + spans[si].nbytes <= off) ++si;
                jobs.push_back(ChunkJob{off, len, si});
            }
        }
        const uint32_t nt = std::min<uint32_t>(std::min<uint32_t>(std::max(num_threads, 1u), 6u),
                                               std::max<uint32_t>(1u, static_cast<uint32_t>(jobs.size())));
        std::atomic<size_t> next_job{0};
        std::atomic<bool> failed{false};
        auto worker = [&]() {
            HANDLE h = ::CreateFileA(shard.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                     FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED,
                                     nullptr);
            HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
            auto* buf = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kAlign, kChunk));
            if (h == INVALID_HANDLE_VALUE || ev == nullptr || buf == nullptr) failed.store(true);
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const auto& job = jobs[ji];
                const uint64_t expect = std::min(job.len, file_size - job.off);
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(job.off & 0xFFFFFFFFull);
                ov.OffsetHigh = static_cast<DWORD>(job.off >> 32);
                ov.hEvent = ev;
                DWORD got = 0;
                const DWORD req = static_cast<DWORD>(align_up(expect, kAlign));
                BOOL ok = ::ReadFile(h, buf, req, nullptr, &ov);
                if (!ok && ::GetLastError() == ERROR_IO_PENDING) ok = TRUE;
                if (!ok || !::GetOverlappedResult(h, &ov, &got, TRUE) || static_cast<uint64_t>(got) < expect) {
                    failed.store(true);
                    break;
                }
                const uint64_t got_end = job.off + expect;
                for (size_t i = job.first_span; i < spans.size(); ++i) {
                    const auto& sp = spans[i];
                    if (sp.file_off >= got_end) break;
                    const uint64_t sp_end = sp.file_off + sp.nbytes;
                    if (sp_end <= job.off) continue;
                    const uint64_t ov_s = std::max(job.off, sp.file_off);
                    const uint64_t ov_e = std::min(got_end, sp_end);
                    std::memcpy(sp.dst + (ov_s - sp.file_off), buf + (ov_s - job.off),
                                static_cast<size_t>(ov_e - ov_s));
                }
            }
            if (buf != nullptr) compat::aligned_free_bytes(buf);
            if (ev != nullptr) ::CloseHandle(ev);
            if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> ws;
            ws.reserve(nt);
            for (uint32_t ti = 0; ti < nt; ++ti) ws.emplace_back(worker);
            for (auto& w : ws) w.join();
        }
        if (!failed.load()) return true;
        // Any failure (e.g. a filesystem that refuses unbuffered reads): redo the whole shard via the mapping.
    }
    if (!ar.map_shard(shard_index, err, /*willneed=*/true)) return false;
    const uint8_t* const sbase = ar.shards()[shard_index].mapped;
    constexpr size_t kChunkOps = 64;
    std::atomic<size_t> next_i{0};
    const uint32_t nt = std::min<uint32_t>(num_threads, static_cast<uint32_t>((spans.size() + kChunkOps - 1u) / kChunkOps));
    if (nt <= 1u) {
        for (const auto& sp : spans) std::memcpy(sp.dst, sbase + sp.file_off, static_cast<size_t>(sp.nbytes));
    } else {
        std::vector<std::thread> ws;
        ws.reserve(nt);
        for (uint32_t ti = 0; ti < nt; ++ti) {
            ws.emplace_back([&]() {
                while (true) {
                    const size_t b = next_i.fetch_add(kChunkOps, std::memory_order_relaxed);
                    if (b >= spans.size()) break;
                    const size_t e = std::min(b + kChunkOps, spans.size());
                    for (size_t i = b; i < e; ++i) {
                        std::memcpy(spans[i].dst, sbase + spans[i].file_off, static_cast<size_t>(spans[i].nbytes));
                    }
                }
            });
        }
        for (auto& w : ws) w.join();
    }
    ar.unmap_shard(shard_index, /*evict_page_cache=*/false);
    return true;
#else
    const auto& shard = ar.shards()[shard_index];
    const uint64_t file_size = shard.file_size;
    int fd_direct = -1;
    if (allow_direct) {
        fd_direct = ::open(shard.path.c_str(), O_RDONLY | O_DIRECT);
    }
    const bool using_direct = (fd_direct >= 0);
    const int fd_buf = shard.fd;

    // Coalesce spans into segments (merging gaps <= 4 MiB) and slice into 4 MiB 4096-aligned I/O chunks.
    constexpr uint64_t kAlign = 4096ull;
    constexpr uint64_t kChunk = 4ull << 20;
    constexpr uint64_t kMergeGap = 4ull << 20;

    std::vector<std::pair<uint64_t, uint64_t>> segs;
    {
        uint64_t cs = spans[0].file_off;
        uint64_t ce = spans[0].file_off + spans[0].nbytes;
        for (size_t i = 1; i < spans.size(); ++i) {
            const uint64_t ns = spans[i].file_off;
            const uint64_t ne = ns + spans[i].nbytes;
            if (ns <= ce + kMergeGap) {
                if (ne > ce) ce = ne;
            } else {
                segs.emplace_back(cs, ce);
                cs = ns;
                ce = ne;
            }
        }
        segs.emplace_back(cs, ce);
    }

    struct ChunkJob {
        uint64_t off;
        uint64_t len;
        size_t first_span;
    };
    std::vector<ChunkJob> jobs;
    size_t si = 0;
    for (const auto& [ss, se] : segs) {
        const uint64_t as = ss & ~(kAlign - 1ull);
        const uint64_t ae = std::min(file_size, align_up(se, kAlign));
        for (uint64_t off = as; off < ae; off += kChunk) {
            const uint64_t len = std::min(kChunk, ae - off);
            while (si < spans.size() && spans[si].file_off + spans[si].nbytes <= off) ++si;
            jobs.push_back(ChunkJob{off, len, si});
        }
    }

    const uint32_t nt = std::min<uint32_t>(std::min<uint32_t>(num_threads, 6u),
                                           std::max<uint32_t>(1u, static_cast<uint32_t>(jobs.size())));
    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    std::string first_err;
    std::atomic<bool> err_taken{false};
    auto set_err = [&](const std::string& msg) {
        if (!err_taken.exchange(true, std::memory_order_acq_rel)) first_err = msg;
        failed.store(true, std::memory_order_release);
    };

    auto worker = [&]() {
        void* raw = nullptr;
        if (::posix_memalign(&raw, kAlign, kChunk) != 0 || !raw) {
            set_err("posix_memalign failed for shard reader");
            return;
        }
        auto* buf = static_cast<uint8_t*>(raw);
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto& job = jobs[ji];
            const uint64_t expect = std::min(job.len, file_size - job.off);
            uint64_t got = 0;
            bool ok = true;
            if (using_direct) {
                const uint64_t req = align_up(expect, kAlign);
                while (got < expect) {
                    const uint64_t rem_req = (req > got) ? (req - got) : kAlign;
                    const ssize_t n = ::pread(fd_direct, buf + got, static_cast<size_t>(rem_req),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    ok = false;
                    break;
                }
            } else {
                ok = false;
            }
            if (!ok) {
                // Fallback to buffered pread on fd_buf (e.g. non-O_DIRECT filesystem or EINVAL at EOF).
                got = 0;
                while (got < expect) {
                    const ssize_t n = ::pread(fd_buf, buf + got, static_cast<size_t>(expect - got),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    set_err("pread failed on " + shard.path + ": " + std::strerror(errno));
                    std::free(raw);
                    return;
                }
            }
            const uint64_t got_end = job.off + std::min(got, expect);
            for (size_t i = job.first_span; i < spans.size(); ++i) {
                const auto& sp = spans[i];
                if (sp.file_off >= got_end) break;
                const uint64_t sp_end = sp.file_off + sp.nbytes;
                if (sp_end <= job.off) continue;
                const uint64_t ov_s = std::max(job.off, sp.file_off);
                const uint64_t ov_e = std::min(got_end, sp_end);
                std::memcpy(sp.dst + (ov_s - sp.file_off), buf + (ov_s - job.off),
                            static_cast<size_t>(ov_e - ov_s));
            }
        }
        std::free(raw);
    };

    if (nt <= 1u) {
        worker();
    } else {
        std::vector<std::thread> ws;
        ws.reserve(nt);
        for (uint32_t ti = 0; ti < nt; ++ti) ws.emplace_back(worker);
        for (auto& w : ws) w.join();
    }

    if (fd_direct >= 0) ::close(fd_direct);
    if (!using_direct && fd_buf >= 0) {
        for (const auto& [ss, se] : segs) {
            ar.evict_range_dontneed(shard_index, ss, se - ss);
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }
    return true;
#endif
}

bool init_ple_store(const SafeTensorsArchive& ar, bool direct_io_ple, PleTableStore& ple, std::string& err) {
    using S = Qwen4A3BShape;
    std::vector<std::string> ple_paths;
    std::unordered_map<uint32_t, uint32_t> shard_to_io_idx;
    ple.total_rows = 0;
    ple.total_bytes = 0;
    for (uint32_t s = 0; s < S::kPleNumShards; ++s) {
        const std::string name =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
        const TensorInfo* t = ar.find(name);
        if (!t || t->dtype != DType::F8_E4M3 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[1]) != S::kPleRowDim) {
            err = "invalid or missing PLE shard tensor: " + name;
            return false;
        }
        auto it = shard_to_io_idx.find(t->shard_index);
        uint32_t io_idx = 0;
        if (it == shard_to_io_idx.end()) {
            io_idx = static_cast<uint32_t>(ple_paths.size());
            shard_to_io_idx.emplace(t->shard_index, io_idx);
            ple_paths.push_back(ar.shards()[t->shard_index].path);
        } else {
            io_idx = it->second;
        }
        const uint64_t rows = static_cast<uint64_t>(t->shape[0]);
        if (s == 0) ple.rows_per_shard = rows;
        ple.shards[s] = {io_idx, t->file_offset, rows};
        ple.total_rows += rows;
        ple.total_bytes += t->nbytes;
    }
    auto read_meta = [&](const std::string& name, void* dst, uint64_t expected_bytes) -> bool {
        const TensorInfo* t = ar.find(name);
        if (!t || t->nbytes != expected_bytes) {
            err = "missing/size-mismatch PLE metadata tensor: " + name;
            return false;
        }
        return ar.read_tensor(*t, dst, err);
    };
    if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                   ple.head_offsets.data(), sizeof(ple.head_offsets))) return false;
    if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                   ple.head_vocab_sizes.data(), sizeof(ple.head_vocab_sizes))) return false;
    if (!read_meta("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                   ple.layer_multipliers.data(), sizeof(ple.layer_multipliers))) return false;
    {
        // SPEC-09 C1: Support both F32 (4 B) and BF16 (2 B, Integral-Inference) PLE weight_scale!
        const std::string ws_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        const TensorInfo* ws_t = ar.find(ws_name);
        if (!ws_t) {
            err = "missing PLE metadata tensor: " + ws_name;
            return false;
        }
        if (ws_t->dtype == DType::F32 && ws_t->nbytes == sizeof(float)) {
            if (!ar.read_tensor(*ws_t, &ple.weight_scale, err)) return false;
        } else if (ws_t->dtype == DType::BF16 && ws_t->nbytes == sizeof(uint16_t)) {
            uint16_t bf16_bits = 0;
            if (!ar.read_tensor(*ws_t, &bf16_bits, err)) return false;
            const uint32_t f32_bits = static_cast<uint32_t>(bf16_bits) << 16;
            std::memcpy(&ple.weight_scale, &f32_bits, sizeof(float));
        } else {
            err = "unsupported dtype/size for PLE weight_scale: " + ws_name;
            return false;
        }
    }
    return ple.io.init(ple_paths, /*queue_depth=*/128, direct_io_ple, err);
}

// Bump when the expert slot layout (shape.hpp offsets / ExpertMeta) changes so old expert store files are rebuilt.
constexpr uint32_t kExpertStoreLayoutVersion = 1;

// The 12 source ranges of every routed expert and where each lands in its kExpertSlotBytes slot.
// Shared by the in-RAM packer and the opt-in expert store builder, so both produce the same bytes.
bool collect_expert_copy_ops(const SafeTensorsArchive& ar, std::vector<ExpertStoreCopyOp>& ops, std::string& err) {
    using S = Qwen4A3BShape;
    ops.clear();
    ops.reserve(static_cast<size_t>(S::kTotalExperts) * 12u);
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lprefix = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            const uint64_t slot_off = (static_cast<uint64_t>(l) * S::kNumExperts + e) * S::kExpertSlotBytes;
            const std::string ep = lprefix + std::to_string(e);
            auto enqueue = [&](const std::string& suf, uint64_t rel_dst, uint64_t expected_b) -> bool {
                const TensorInfo* info = ar.find(ep + suf);
                if (!info || info->nbytes != expected_b) {
                    err = "missing/bad expert tensor " + ep + suf;
                    return false;
                }
                ops.push_back(ExpertStoreCopyOp{info->shard_index, static_cast<uint32_t>(expected_b),
                                                info->file_offset, slot_off + rel_dst});
                return true;
            };
            if (!enqueue(".gate_proj.weight", S::kGateDataOff, S::kGateDataBytes)) return false;
            if (!enqueue(".gate_proj.weight_scale", S::kGateScaleOff, S::kGateScaleBytes)) return false;
            if (!enqueue(".up_proj.weight", S::kUpDataOff, S::kUpDataBytes)) return false;
            if (!enqueue(".up_proj.weight_scale", S::kUpScaleOff, S::kUpScaleBytes)) return false;
            if (!enqueue(".down_proj.weight", S::kDownDataOff, S::kDownDataBytes)) return false;
            if (!enqueue(".down_proj.weight_scale", S::kDownScaleOff, S::kDownScaleBytes)) return false;
            if (!enqueue(".gate_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, gate_input_scale), sizeof(float))) return false;
            if (!enqueue(".gate_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, gate_weight_scale2), sizeof(float))) return false;
            if (!enqueue(".up_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, up_input_scale), sizeof(float))) return false;
            if (!enqueue(".up_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, up_weight_scale2), sizeof(float))) return false;
            if (!enqueue(".down_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, down_input_scale), sizeof(float))) return false;
            if (!enqueue(".down_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, down_weight_scale2), sizeof(float))) return false;
        }
    }
    return true;
}

}  // namespace

bool build_expert_store_spec(const SafeTensorsArchive& ar, ExpertStoreSpec& spec, std::string& err) {
    using S = Qwen4A3BShape;
    spec = ExpertStoreSpec{};
    for (const auto& sh : ar.shards()) spec.shard_paths.push_back(sh.path);
    spec.slot_bytes = S::kExpertSlotBytes;
    spec.num_slots = S::kTotalExperts;
    spec.layout_version = kExpertStoreLayoutVersion;
    return collect_expert_copy_ops(ar, spec.ops, err);
}

struct Qwen4Weights::PreloadState {
    std::string model_dir;
    bool direct_io_ple{true};
    bool valid{false};
    bool embed_loaded{false};
    bool thp_reserved{false};
    bool sc6{false};
    HostMemInfo pre_host_mem{};
    SafeTensorsArchive ar;
    std::vector<std::vector<ExpertCopyOp>> expert_ops_by_shard;
    std::vector<std::vector<Sc6ScaleCopyOp>> sc6_scale_ops_by_shard;
    Sc6PackAccum sc6_accum;
    std::vector<uint8_t> expert_shard_done;
    double preload_sec{0.0};
};

Qwen4Weights::Qwen4Weights() = default;

Qwen4Weights::~Qwen4Weights() {
    // Remove layout metadata before dense_vram frees the allocation.
    ops::q6_unregister_bitplane(lm_head.blocks);
    for (const auto& lw : layers) {
        ops::fp8_nvfp4_unregister(lw.attn_hc.up.data);
        ops::fp8_nvfp4_unregister(lw.mlp_hc.up.data);
    }
    ops::fp8_nvfp4_unregister(final_hc_mixer.up.data);
}

bool Qwen4Weights::preload_host(const std::string& model_dir,
                                bool direct_io_ple,
                                const std::atomic<bool>* stop_early,
                                std::string& err) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;

    preload_.reset();
    if (!fast_load_enabled()) return true;

    const auto t0 = Clock::now();
    auto ps = std::make_unique<PreloadState>();
    ps->model_dir = model_dir;
    ps->direct_io_ple = direct_io_ple;

    if (!load_config(model_dir, config, err)) return false;
    std::string mismatch;
    if (!config.matches_a3b_shape(mismatch)) {
        err = "config does not match Qwen4-35B-A3B shape: " + mismatch;
        return false;
    }

    const auto t_ar0 = Clock::now();
    if (!ps->ar.open(model_dir, err)) return false;
    const double ar_open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ar0).count();
    const auto t_ple0 = Clock::now();
    if (!init_ple_store(ps->ar, direct_io_ple, ple, err)) return false;
    const double ple_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ple0).count();

    ps->pre_host_mem = query_host_mem_info();
    const bool file_store = (expert_store.mode == ExpertStoreMode::Mmap);
    const bool use_sc6 = (!file_store) && sc6_scales_enabled();
    ps->sc6 = use_sc6;
    const uint64_t slot_bytes = use_sc6 ? S::kSc6ExpertSlotBytes : S::kExpertSlotBytes;
    const uint64_t embed_bytes = static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * sizeof(uint16_t);
    const uint64_t experts_bytes = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes;
    const uint64_t needed_host = embed_bytes + (file_store ? 0ull : experts_bytes);
    const bool host_ram_ok =
        (ps->pre_host_mem.total_bytes == 0) ||
        (ps->pre_host_mem.total_bytes + ps->pre_host_mem.swap_free_bytes >= needed_host + (1ull << 30));

    const uint32_t num_threads = std::min<uint32_t>(12, std::max<uint32_t>(1, std::thread::hardware_concurrency()));
    ps->expert_ops_by_shard.resize(ps->ar.shards().size());
    ps->sc6_scale_ops_by_shard.resize(ps->ar.shards().size());
    ps->expert_shard_done.assign(ps->ar.shards().size(), 0u);

    double ops_ms = 0.0;
    double thp_ms = 0.0;
    if (!file_store && host_ram_ok) {
        const auto t_ops0 = Clock::now();
        if (use_sc6) {
            if (!collect_sc6_expert_ops(ps->ar, ps->expert_ops_by_shard, ps->sc6_scale_ops_by_shard, err)) return false;
            ps->sc6_accum.reset(S::kTotalExperts);
        } else {
            std::vector<ExpertStoreCopyOp> all_ops;
            if (!collect_expert_copy_ops(ps->ar, all_ops, err)) return false;
            for (auto& v : ps->expert_ops_by_shard) v.reserve(24576);
            for (const auto& op : all_ops) {
                ps->expert_ops_by_shard[op.shard].push_back(ExpertCopyOp{op.src_off, op.dst_off, op.nbytes});
            }
            for (auto& v : ps->expert_ops_by_shard) {
                std::sort(v.begin(), v.end(), [](const ExpertCopyOp& a, const ExpertCopyOp& b) {
                    return a.file_off < b.file_off;
                });
            }
        }
        ops_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ops0).count();
        const auto t_thp0 = Clock::now();
        if (!pinned_experts.reserve_thp_host(experts_bytes, err)) return false;
        thp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_thp0).count();
        ps->thp_reserved = true;
    }

    auto should_stop = [&]() -> bool {
        return stop_early != nullptr && stop_early->load(std::memory_order_acquire);
    };

    double emb_ms = 0.0;
    double pre_exp_ms = 0.0;
    uint32_t pre_shards = 0;

    // While the GPU is still waking from PCIe D3cold, stream embed_tokens and expert-only byte ranges
    // into host RAM via multi-threaded O_DIRECT pread (0 OS page cache, ~5.3 GB/s).
    if (!should_stop() && host_ram_ok) {
        const auto t_emb0 = Clock::now();
        const TensorInfo* emb = ps->ar.find("model.language_model.embed_tokens.weight");
        if (emb && emb->dtype == DType::BF16 && emb->nbytes == embed_bytes) {
            host_embed_tokens.resize(static_cast<size_t>(S::kVocabSize) * S::kHiddenSize);
            std::vector<CopySpan> emb_spans = {
                CopySpan{emb->file_offset, reinterpret_cast<uint8_t*>(host_embed_tokens.data()), emb->nbytes}};
            if (!read_spans_parallel(ps->ar, emb->shard_index, direct_io_ple, emb_spans, num_threads, err)) {
                return false;
            }
            ps->embed_loaded = true;
        }
        emb_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_emb0).count();
    }

    if (ps->thp_reserved && !should_stop()) {
        const auto t_pe0 = Clock::now();
        uint8_t* const exp_base = pinned_experts.host_base();
        // Start from highest-index shards (shard 11 has only 10 MB of dense weights) and stop as soon as GPU wakes.
        for (int s = static_cast<int>(ps->ar.shards().size()) - 1; s >= 0; --s) {
            if (should_stop()) break;
            const auto& ops = ps->expert_ops_by_shard[static_cast<size_t>(s)];
            const auto& sops = ps->sc6_scale_ops_by_shard[static_cast<size_t>(s)];
            if (ops.empty() && sops.empty()) continue;
            const uint32_t su = static_cast<uint32_t>(s);
            std::vector<uint8_t> raw_scales;
            std::vector<uint64_t> raw_offs;
            std::vector<CopySpan> exp_spans;
            exp_spans.reserve(ops.size() + sops.size());
            for (const auto& op : ops) {
                exp_spans.push_back(CopySpan{op.file_off, exp_base + op.dst_off, op.nbytes});
            }
            if (use_sc6 && !sops.empty()) {
                raw_offs.resize(sops.size());
                uint64_t total_sc = 0ull;
                for (size_t i = 0; i < sops.size(); ++i) {
                    raw_offs[i] = total_sc;
                    total_sc += sops[i].nbytes;
                }
                raw_scales.resize(static_cast<size_t>(total_sc));
                for (size_t i = 0; i < sops.size(); ++i) {
                    exp_spans.push_back(CopySpan{sops[i].file_off, raw_scales.data() + raw_offs[i], sops[i].nbytes});
                }
                std::sort(exp_spans.begin(), exp_spans.end(), [](const CopySpan& a, const CopySpan& b) {
                    return a.file_off < b.file_off;
                });
            }
            if (!read_spans_parallel(ps->ar, su, direct_io_ple, exp_spans, num_threads, err)) return false;
            if (use_sc6 && !sops.empty()) {
                pack_sc6_scale_ops_parallel(sops, raw_scales.data(), &raw_offs, exp_base, ps->sc6_accum, num_threads);
            }
            ps->expert_shard_done[su] = 1u;
            ++pre_shards;
        }
        pre_exp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pe0).count();
    }

    ps->preload_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    if (load_profile_enabled()) {
        std::fprintf(stderr,
                     "[load-prof] preload: total=%.0fms ar_open=%.0fms ple=%.0fms collect_ops=%.0fms "
                     "reserve_thp=%.0fms embed=%.0fms pre_exp=%.0fms(%u shards)\n",
                     ps->preload_sec * 1000.0, ar_open_ms, ple_ms, ops_ms, thp_ms, emb_ms, pre_exp_ms, pre_shards);
    }
    ps->valid = true;
    preload_ = std::move(ps);
    return true;
}

bool Qwen4Weights::load(const std::string& model_dir,
                        const DeviceInfo& dev,
                        uint32_t ctx_tokens,
                        bool direct_io_ple,
                        std::string& err,
                        uint64_t extra_vram_reserve_bytes,
                        bool defer_expert_cache) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;

    this->model_dir = model_dir;
    lora_loaded = false;
    lora_rank = 0;
    lora_alpha = 0.0f;
    lora_effective_scale = 0.0f;
    lora_merged_pairs = 0;
    lora_total_pairs = 0;
    lora_merge_sec = 0.0;
    lora_base_model.clear();

    const bool use_fast_load = fast_load_enabled();
    std::unique_ptr<PreloadState> pre;
    if (use_fast_load && preload_ && preload_->valid &&
        preload_->model_dir == model_dir && preload_->direct_io_ple == direct_io_ple) {
        pre = std::move(preload_);
    } else {
        preload_.reset();
    }

    if (!pre) {
        if (!load_config(model_dir, config, err)) return false;
        std::string mismatch;
        if (!config.matches_a3b_shape(mismatch)) {
            err = "config does not match Qwen4-35B-A3B shape: " + mismatch;
            return false;
        }
    }

    LoraAdapter lora;
    if (!lora_dir.empty()) {
        if (!lora.load(lora_dir, lora_scale, err)) return false;
    }

    SafeTensorsArchive local_ar;
    if (!pre) {
        if (!local_ar.open(model_dir, err)) return false;
    }
    SafeTensorsArchive& ar = pre ? pre->ar : local_ar;

    const bool dense_bf16 =
        (std::getenv("EXTENSA_DENSE_BF16") != nullptr && std::atoi(std::getenv("EXTENSA_DENSE_BF16")) != 0);
    const MemoryPlan plan = compute_memory_plan(config, dev, ctx_tokens, /*fp8_dense=*/!dense_bf16, /*q4_kv=*/false);
    const bool use_sc6 = (expert_store.mode != ExpertStoreMode::Mmap) && plan.sc6_scales;
    expert_layout = use_sc6 ? ExpertSlotLayout::packed_sc6() : ExpertSlotLayout::legacy_u8();
    expert_cpu_only.clear();
    sc6_outlier_scales_.clear();
    sc6_outlier_count = 0u;
    if (pre && pre->thp_reserved && pre->sc6 != use_sc6) {
        // Rare mismatch (e.g. Pascal cc < 7 where plan disables SC6 after preload): discard preload arena cleanly.
        pinned_experts.release();
        pre->thp_reserved = false;
        pre->expert_shard_done.assign(pre->ar.shards().size(), 0u);
    }
    const DenseNvfp4Policy nvfp4 = plan.nvfp4_policy;
    nvfp4_policy = nvfp4;
    for (auto& lw : layers) {
        ops::fp8_nvfp4_unregister(lw.attn_hc.up.data);
        ops::fp8_nvfp4_unregister(lw.mlp_hc.up.data);
    }
    ops::fp8_nvfp4_unregister(final_hc_mixer.up.data);
    const uint64_t lora_staging_bytes =
        lora.is_loaded() ? std::max<uint64_t>(4ull << 20, align_up(lora.max_ab_bytes() + 512, 4096)) : 0ull;

    // Upfront VRAM & host RAM checks so tight laptops get an actionable error instead of raw OOM/SIGKILL.
    {
        auto gib_str = [](uint64_t b) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
            return std::string(buf);
        };
        const uint64_t staging_bytes =
            dense_bf16 ? lora_staging_bytes
                       : (static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096 + lora_staging_bytes);
        const uint64_t min_vram_load = plan.dense_vram_bytes + staging_bytes;
        const uint64_t min_vram_run = plan.dense_vram_bytes + plan.gdn_state_vram_bytes +
                                      plan.qsa_kv_vram_bytes + plan.workspace_vram_bytes + extra_vram_reserve_bytes;
        const uint64_t min_vram = std::max(min_vram_load, min_vram_run);
        if (dev.vram_free_bytes > 0 && dev.vram_free_bytes < min_vram) {
            err = "insufficient free GPU VRAM: " + gib_str(dev.vram_free_bytes) + " free on " + dev.name +
                  ", need at least " + gib_str(min_vram) + " (close GPU-heavy apps or stop other models)";
            return false;
        }

        const HostMemInfo hmem = pre ? pre->pre_host_mem : query_host_mem_info();
        // The opt-in file-backed store keeps experts in the page cache, so only embeddings need RAM + swap.
        const bool file_store = (expert_store.mode == ExpertStoreMode::Mmap);
        const uint64_t needed_host = plan.host_embed_ram_bytes + (file_store ? 0ull : plan.pinned_experts_ram_bytes);
        if (hmem.total_bytes > 0 && hmem.total_bytes + hmem.swap_free_bytes < needed_host + (1ull << 30)) {
            err = "insufficient host memory for offloaded NVFP4 experts: need ~" + gib_str(needed_host) +
                  " (32 GB RAM recommended for 8 GB GPUs; detected " + gib_str(hmem.total_bytes) +
                  " RAM + " + gib_str(hmem.swap_free_bytes) + " free swap)";
#ifndef _WIN32
            if (!file_store) {
                err += "; or pass --expert-store mmap to page experts from a one-time " +
                       gib_str(plan.pinned_experts_ram_bytes) + " cache file on disk";
            }
#endif
            return false;
        }
        constexpr uint64_t kPinHeadroomBytes = 2560ull << 20;  // 2.5 GiB OS headroom
        if (!file_store && hmem.available_bytes > 0 &&
            hmem.available_bytes < plan.pinned_experts_ram_bytes + kPinHeadroomBytes) {
            const PartialPinPlan pp = compute_partial_pin_plan(
                plan.pinned_experts_ram_bytes, hmem.available_bytes, kPinHeadroomBytes);
            if (pp.target_pin_bytes > 0) {
                std::fprintf(stderr,
                             "[extensa] note: %s host RAM available (< %.1f GiB for full pin) — "
                             "using partial 2 MiB THP pinning (%s / %s pinned across %u slabs, leaving 2.5 GiB OS headroom).\n",
                             gib_str(hmem.available_bytes).c_str(),
                             static_cast<double>(plan.pinned_experts_ram_bytes + kPinHeadroomBytes) / (1024.0 * 1024.0 * 1024.0),
                             gib_str(pp.target_pin_bytes).c_str(),
                             gib_str(pp.total_bytes).c_str(),
                             pp.num_slabs);
            } else {
                std::fprintf(stderr,
                             "[extensa] note: %s host RAM available (< 2.5 GiB headroom for pinning) — "
                             "using laptop-safe pageable THP expert arena.\n",
                             gib_str(hmem.available_bytes).c_str());
            }
#ifndef _WIN32
            if (hmem.available_bytes < plan.pinned_experts_ram_bytes) {
                std::fprintf(stderr,
                             "[extensa] hint: the expert arena does not fit in RAM and will swap. "
                             "--expert-store mmap (EXTENSA_EXPERT_STORE=mmap) pages experts from a one-time %s "
                             "cache file instead.\n",
                             gib_str(plan.pinned_experts_ram_bytes).c_str());
            }
#endif
        }
    }

    // 1. Setup PLE io_uring store (Shards 1..5, ZERO RAM copy!)
    if (!pre) {
        if (!init_ple_store(ar, direct_io_ple, ple, err)) return false;
    }

    if (!use_fast_load) {
        // Legacy sequential loader (EXTENSA_FAST_LOAD=0 rollback & A/B baseline).
        {
            const TensorInfo* emb = ar.find("model.language_model.embed_tokens.weight");
            if (!emb || emb->dtype != DType::BF16 || emb->nbytes != plan.host_embed_ram_bytes) {
                err = "missing or malformed embed_tokens.weight";
                return false;
            }
            host_embed_tokens.resize(static_cast<size_t>(S::kVocabSize) * S::kHiddenSize);
            if (!ar.read_tensor(*emb, host_embed_tokens.data(), err)) return false;
            if (lora.is_loaded()) {
                if (!lora.maybe_merge_cpu(host_embed_tokens.data(), "model.language_model.embed_tokens.weight",
                                          S::kVocabSize, S::kHiddenSize, err)) {
                    return false;
                }
            }
        }

        const auto t_dense0 = Clock::now();
        ops::q6_unregister_bitplane(lm_head.blocks);
        lm_head = {};
        if (!dense_vram.init(plan.dense_vram_bytes, err)) return false;
        {
            VramArena staging;
            if (!dense_bf16) {
                const uint64_t max_bf16_bytes =
                    static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096 + lora_staging_bytes;
                if (!staging.init(max_bf16_bytes, err)) return false;
            } else if (lora.is_loaded()) {
                if (!staging.init(lora_staging_bytes, err)) return false;
            }
            StagingUploader up{ar, dense_vram, staging, dense_bf16, lora.is_loaded() ? &lora : nullptr, nullptr};

            const bool reclaim = !dense_bf16 && vram_reclaim_enabled() && vram_reclaim_weights_enabled();
            auto load_hc = [&](const std::string& prefix, bool has_inject, HyperConnWeights& hc) -> bool {
                if (nvfp4.hc_nvfp4) {
                    if (!up.load_q6_as_nvfp4(prefix + ".input_mix_weight_down.weight", S::kHcLowRank, S::kHcStreamDim, hc.down, err))
                        return false;
                } else {
                    if (!up.load_q6_quant(prefix + ".input_mix_weight_down.weight", S::kHcLowRank, S::kHcStreamDim, hc.down, err))
                        return false;
                }
                if (nvfp4.hc_nvfp4 || nvfp4.hc_up_nvfp4) {
                    if (!up.load_fp8_as_nvfp4(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, err))
                        return false;
                } else if (reclaim) {
                    if (!up.load_fp8_as_q6_256(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, err))
                        return false;
                } else {
                    if (!up.load_fp8_quant(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, err))
                        return false;
                }
                if (!up.load_f32_vec(prefix + ".hc_norm.weight", F32Transform::AddOne, hc.hc_norm, err)) return false;
                if (has_inject) {
                    if (!up.load_bf16_raw(prefix + ".block_inject_weight.weight", hc.block_inject, err)) return false;
                }
                return true;
            };

            for (uint32_t l = 0; l < S::kNumLayers; ++l) {
                auto& lw = layers[l];
                lw.is_qsa = S::is_qsa_layer(l);
                const std::string lp = "model.language_model.layers." + std::to_string(l);

                if (!load_hc(lp + ".attn_hyper_connection", true, lw.attn_hc)) return false;
                if (!load_hc(lp + ".mlp_hyper_connection", true, lw.mlp_hc)) return false;

                if (!lw.is_qsa) {
                    const std::string ap = lp + ".linear_attn";
                    if (!up.load_q6_quant(ap + ".in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize, lw.gdn_qkv, err)) return false;
                    if (!up.load_q6_quant(ap + ".in_proj_z.weight", S::kGdnValDim, S::kHiddenSize, lw.gdn_z, err)) return false;
                    if (!up.load_q6_quant(ap + ".out_proj.weight", S::kHiddenSize, S::kGdnValDim, lw.gdn_out, err)) return false;
                    if (!up.load_bf16_raw(ap + ".in_proj_a.weight", lw.gdn_in_a, err)) return false;
                    if (!up.load_bf16_raw(ap + ".in_proj_b.weight", lw.gdn_in_b, err)) return false;
                    if (!up.load_f32_vec(ap + ".conv1d.weight", F32Transform::Identity, lw.gdn_conv1d, err)) return false;
                    if (!up.load_f32_vec(ap + ".A_log", F32Transform::NegExp, lw.gdn_a_negexp, err)) return false;
                    if (!up.load_f32_vec(ap + ".dt_bias", F32Transform::Identity, lw.gdn_dt_bias, err)) return false;
                    if (!up.load_f32_vec(ap + ".norm.weight", F32Transform::Identity, lw.gdn_norm, err)) return false;
                } else {
                    const std::string ap = lp + ".self_attn";
                    auto load_qsa_mat = [&](const std::string& n, uint32_t r, uint32_t c, ops::Q6Matrix& m, bool is_qo) {
                        const bool use_fp4 = nvfp4.qsa_nvfp4 || (is_qo && nvfp4.qsa_qo_nvfp4);
                        return use_fp4 ? up.load_q6_as_nvfp4(n, r, c, m, err)
                                       : up.load_q6_quant(n, r, c, m, err);
                    };
                    if (!load_qsa_mat(ap + ".q_proj.weight", S::kQsaQProjOut, S::kHiddenSize, lw.qsa_q, true)) return false;
                    if (!load_qsa_mat(ap + ".k_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_k, false)) return false;
                    if (!load_qsa_mat(ap + ".v_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_v, false)) return false;
                    if (!load_qsa_mat(ap + ".o_proj.weight", S::kHiddenSize, S::kQsaQDim, lw.qsa_o, true)) return false;
                    if (!load_qsa_mat(ap + ".indexer.index_qk_proj.weight", S::kIdxProjOut, S::kHiddenSize, lw.idx_qk, false)) return false;
                    if (!up.load_f32_vec(ap + ".q_norm.weight", F32Transform::AddOne, lw.qsa_q_norm, err)) return false;
                    if (!up.load_f32_vec(ap + ".k_norm.weight", F32Transform::AddOne, lw.qsa_k_norm, err)) return false;
                    if (!up.load_f32_vec(ap + ".indexer.q_layernorm.weight", F32Transform::AddOne, lw.idx_q_ln, err)) return false;
                    if (!up.load_f32_vec(ap + ".indexer.k_layernorm.weight", F32Transform::AddOne, lw.idx_k_ln, err)) return false;
                }

                if (reclaim) {
                    lw.router_gate = nullptr;
                    if (!up.load_q6_quant(lp + ".mlp.gate.weight", S::kNumExperts, S::kHiddenSize, lw.router_gate_q6, err)) return false;
                } else {
                    lw.router_gate_q6 = {};
                    if (!up.load_bf16_raw(lp + ".mlp.gate.weight", lw.router_gate, err)) return false;
                }
                auto load_sh_mat = [&](const std::string& n, uint32_t r, uint32_t c, ops::MxFp8Matrix& m) {
                    return nvfp4.shared_nvfp4 ? up.load_mxfp8_as_nvfp4(n, r, c, m, err)
                                              : up.load_mxfp8_quant(n, r, c, m, err);
                };
                if (!load_sh_mat(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_gate)) return false;
                if (!load_sh_mat(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_up)) return false;
                if (!load_sh_mat(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter, lw.shared_down)) return false;
                if (!up.load_bf16_raw(lp + ".mlp.shared_expert_gate.weight", lw.shared_expert_gate, err)) return false;
            }

            const std::string pp = "model.language_model.layers.1.ple";
            if (!up.load_q6_quant(pp + ".key_proj.weight", S::kHcStreamDim, S::kHiddenSize, ple_key_proj, err)) return false;
            if (!up.load_q6_quant(pp + ".value_proj.weight", S::kHiddenSize, S::kHiddenSize, ple_val_proj, err)) return false;
            if (!up.load_f32_vec(pp + ".conv1d.weight", F32Transform::Identity, ple_conv1d, err)) return false;
            if (!up.load_f32_vec(pp + ".norm_conv.weight", F32Transform::AddOne, ple_norm_conv, err)) return false;
            if (!up.load_f32_vec(pp + ".norm_key.weight", F32Transform::AddOne, ple_norm_key, err)) return false;
            if (!up.load_f32_vec(pp + ".norm_query.weight", F32Transform::AddOne, ple_norm_query, err)) return false;

            if (!load_hc("model.language_model.hyper_connection_mixer", false, final_hc_mixer)) return false;
            if (!up.load_q6_quant("lm_head.weight", S::kVocabSize, S::kHiddenSize, lm_head, err)) return false;
            if (!cuda_sync(err)) return false;
            if (lora.is_loaded()) {
                if (!lora.verify_all_applied(err)) return false;
                lora_loaded = true;
                lora_rank = lora.config().r;
                lora_alpha = lora.config().lora_alpha;
                lora_effective_scale = lora.default_effective_scale();
                lora_merged_pairs = static_cast<uint32_t>(lora.applied_count());
                lora_total_pairs = static_cast<uint32_t>(lora.pair_count());
                lora_merge_sec = lora.merge_sec();
                lora_base_model = lora.config().base_model_name_or_path;
                lora.close();
                std::fprintf(stderr,
                             "[extensa] lora=%s r=%u alpha=%.4g scale=%.4g merged=%u/%u in %.2fs\n",
                             lora_dir.c_str(), lora_rank, static_cast<double>(lora_alpha),
                             static_cast<double>(lora_effective_scale),
                             lora_merged_pairs, lora_total_pairs, lora_merge_sec);
            }
        }
        for (uint32_t s = 0; s < ar.shards().size(); ++s) {
            ar.unmap_shard(s);
        }
        dense_load_sec = std::chrono::duration<double>(Clock::now() - t_dense0).count();

        const auto t_exp0 = Clock::now();
        if (expert_store.mode == ExpertStoreMode::Mmap) {
            if (!map_expert_store(model_dir, ar, err)) return false;
        } else if (!pack_experts_in_ram(ar, plan.pinned_experts_ram_bytes, err)) {
            return false;
        }
        ar.close();
        experts_load_sec = std::chrono::duration<double>(Clock::now() - t_exp0).count();
    } else {
        // Fast single-pass per-shard loader:
        // - Maps each active shard ONCE with selective coalesced MADV_WILLNEED (skips 0.89 GB visual.* on shard 6
        //   and skips already-packed experts from preload_host, and skips all 19.7 GB experts in mmap mode).
        // - Runs 12-thread CPU expert+embed packing CONCURRENTLY with double-buffered pinned GPU dense upload/quantize.
        // - Evicts each shard once before moving to the next (peak page cache <= 1 shard).
        // - Finalizes 2 MiB THP cudaHostRegister once on the already-populated expert arena (no zero-fault pass).
        const auto t_stream0 = Clock::now();
        const uint32_t num_shards = static_cast<uint32_t>(ar.shards().size());
        const bool ram_experts = (expert_store.mode != ExpertStoreMode::Mmap);

        const TensorInfo* emb_info = ar.find("model.language_model.embed_tokens.weight");
        if (!emb_info || emb_info->dtype != DType::BF16 || emb_info->nbytes != plan.host_embed_ram_bytes) {
            err = "missing or malformed embed_tokens.weight";
            return false;
        }
        const bool embed_already_loaded = (pre && pre->embed_loaded);
        if (!embed_already_loaded) {
            host_embed_tokens.resize(static_cast<size_t>(S::kVocabSize) * S::kHiddenSize);
        }

        // Collect all dense tensor tasks grouped by shard & sorted by file_offset.
        std::vector<std::vector<DenseLoadTask>> dense_by_shard(num_shards);
        auto add_dense = [&](DenseLoadTask task) -> bool {
            const TensorInfo* t = ar.find(task.name);
            if (!t) {
                err = "missing tensor: " + task.name;
                return false;
            }
            task.info = t;
            dense_by_shard[t->shard_index].push_back(std::move(task));
            return true;
        };
        auto add_q6 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Q6Matrix& dst, bool as_nvfp4 = false) -> bool {
            DenseLoadTask t;
            t.kind = as_nvfp4 ? DenseKind::Q6Nvfp4 : DenseKind::Q6;
            t.name = name;
            t.rows = rows;
            t.cols = cols;
            t.dst_q6 = &dst;
            return add_dense(std::move(t));
        };
        const bool reclaim = !dense_bf16 && vram_reclaim_enabled() && vram_reclaim_weights_enabled();
        auto add_fp8 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Fp8Matrix& dst,
                           bool as_nvfp4 = false, bool as_q6_256 = false) -> bool {
            DenseLoadTask t;
            t.kind = as_nvfp4 ? DenseKind::Fp8Nvfp4 : (as_q6_256 ? DenseKind::Fp8Q6256 : DenseKind::FP8);
            t.name = name;
            t.rows = rows;
            t.cols = cols;
            t.dst_fp8 = &dst;
            return add_dense(std::move(t));
        };
        auto add_mxfp8 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::MxFp8Matrix& dst, bool as_nvfp4 = false) -> bool {
            DenseLoadTask t;
            t.kind = as_nvfp4 ? DenseKind::MxFp8Nvfp4 : DenseKind::MXFP8;
            t.name = name;
            t.rows = rows;
            t.cols = cols;
            t.dst_mxfp8 = &dst;
            return add_dense(std::move(t));
        };
        auto add_bf16 = [&](const std::string& name, uint16_t*& dst) -> bool {
            DenseLoadTask t;
            t.kind = DenseKind::BF16Raw;
            t.name = name;
            t.dst_bf16 = &dst;
            return add_dense(std::move(t));
        };
        auto add_f32 = [&](const std::string& name, F32Transform xform, float*& dst) -> bool {
            DenseLoadTask t;
            t.kind = DenseKind::F32Vec;
            t.f32_xform = xform;
            t.name = name;
            t.dst_f32 = &dst;
            return add_dense(std::move(t));
        };
        auto add_hc = [&](const std::string& prefix, bool has_inject, HyperConnWeights& hc) -> bool {
            if (!add_q6(prefix + ".input_mix_weight_down.weight", S::kHcLowRank, S::kHcStreamDim, hc.down, nvfp4.hc_nvfp4)) return false;
            const bool up_fp4 = nvfp4.hc_nvfp4 || nvfp4.hc_up_nvfp4;
            if (!add_fp8(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, up_fp4, !up_fp4 && reclaim)) return false;
            if (!add_f32(prefix + ".hc_norm.weight", F32Transform::AddOne, hc.hc_norm)) return false;
            if (has_inject) {
                if (!add_bf16(prefix + ".block_inject_weight.weight", hc.block_inject)) return false;
            }
            return true;
        };

        for (uint32_t l = 0; l < S::kNumLayers; ++l) {
            auto& lw = layers[l];
            lw.is_qsa = S::is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l);

            if (!add_hc(lp + ".attn_hyper_connection", true, lw.attn_hc)) return false;
            if (!add_hc(lp + ".mlp_hyper_connection", true, lw.mlp_hc)) return false;

            if (!lw.is_qsa) {
                const std::string ap = lp + ".linear_attn";
                if (!add_q6(ap + ".in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize, lw.gdn_qkv)) return false;
                if (!add_q6(ap + ".in_proj_z.weight", S::kGdnValDim, S::kHiddenSize, lw.gdn_z)) return false;
                if (!add_q6(ap + ".out_proj.weight", S::kHiddenSize, S::kGdnValDim, lw.gdn_out)) return false;
                if (!add_bf16(ap + ".in_proj_a.weight", lw.gdn_in_a)) return false;
                if (!add_bf16(ap + ".in_proj_b.weight", lw.gdn_in_b)) return false;
                if (!add_f32(ap + ".conv1d.weight", F32Transform::Identity, lw.gdn_conv1d)) return false;
                if (!add_f32(ap + ".A_log", F32Transform::NegExp, lw.gdn_a_negexp)) return false;
                if (!add_f32(ap + ".dt_bias", F32Transform::Identity, lw.gdn_dt_bias)) return false;
                if (!add_f32(ap + ".norm.weight", F32Transform::Identity, lw.gdn_norm)) return false;
            } else {
                const std::string ap = lp + ".self_attn";
                const bool qo_fp4 = nvfp4.qsa_nvfp4 || nvfp4.qsa_qo_nvfp4;
                if (!add_q6(ap + ".q_proj.weight", S::kQsaQProjOut, S::kHiddenSize, lw.qsa_q, qo_fp4)) return false;
                if (!add_q6(ap + ".k_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_k, nvfp4.qsa_nvfp4)) return false;
                if (!add_q6(ap + ".v_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_v, nvfp4.qsa_nvfp4)) return false;
                if (!add_q6(ap + ".o_proj.weight", S::kHiddenSize, S::kQsaQDim, lw.qsa_o, qo_fp4)) return false;
                if (!add_q6(ap + ".indexer.index_qk_proj.weight", S::kIdxProjOut, S::kHiddenSize, lw.idx_qk, nvfp4.qsa_nvfp4)) return false;
                if (!add_f32(ap + ".q_norm.weight", F32Transform::AddOne, lw.qsa_q_norm)) return false;
                if (!add_f32(ap + ".k_norm.weight", F32Transform::AddOne, lw.qsa_k_norm)) return false;
                if (!add_f32(ap + ".indexer.q_layernorm.weight", F32Transform::AddOne, lw.idx_q_ln)) return false;
                if (!add_f32(ap + ".indexer.k_layernorm.weight", F32Transform::AddOne, lw.idx_k_ln)) return false;
            }

            if (reclaim) {
                lw.router_gate = nullptr;
                if (!add_q6(lp + ".mlp.gate.weight", S::kNumExperts, S::kHiddenSize, lw.router_gate_q6)) return false;
            } else {
                lw.router_gate_q6 = {};
                if (!add_bf16(lp + ".mlp.gate.weight", lw.router_gate)) return false;
            }
            if (!add_mxfp8(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_gate, nvfp4.shared_nvfp4)) return false;
            if (!add_mxfp8(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_up, nvfp4.shared_nvfp4)) return false;
            if (!add_mxfp8(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter, lw.shared_down, nvfp4.shared_nvfp4)) return false;
            if (!add_bf16(lp + ".mlp.shared_expert_gate.weight", lw.shared_expert_gate)) return false;
        }

        const std::string pp = "model.language_model.layers.1.ple";
        if (!add_q6(pp + ".key_proj.weight", S::kHcStreamDim, S::kHiddenSize, ple_key_proj)) return false;
        if (!add_q6(pp + ".value_proj.weight", S::kHiddenSize, S::kHiddenSize, ple_val_proj)) return false;
        if (!add_f32(pp + ".conv1d.weight", F32Transform::Identity, ple_conv1d)) return false;
        if (!add_f32(pp + ".norm_conv.weight", F32Transform::AddOne, ple_norm_conv)) return false;
        if (!add_f32(pp + ".norm_key.weight", F32Transform::AddOne, ple_norm_key)) return false;
        if (!add_f32(pp + ".norm_query.weight", F32Transform::AddOne, ple_norm_query)) return false;

        if (!add_hc("model.language_model.hyper_connection_mixer", false, final_hc_mixer)) return false;
        if (!add_q6("lm_head.weight", S::kVocabSize, S::kHiddenSize, lm_head)) return false;

        for (auto& v : dense_by_shard) {
            std::sort(v.begin(), v.end(), [](const DenseLoadTask& a, const DenseLoadTask& b) {
                return a.info->file_offset < b.info->file_offset;
            });
        }

        // Prepare expert copy ops & reserve 2 MiB THP host arena (if not already reserved by preload_host).
        std::vector<std::vector<ExpertCopyOp>> local_expert_ops;
        std::vector<std::vector<Sc6ScaleCopyOp>> local_sc6_scale_ops;
        Sc6PackAccum local_sc6_accum;
        std::vector<uint8_t> local_expert_done(num_shards, 0u);
        const bool reuse_pre_thp = (pre && pre->thp_reserved && pre->sc6 == use_sc6);
        if (ram_experts) {
            if (!reuse_pre_thp) {
                if (use_sc6) {
                    if (!collect_sc6_expert_ops(ar, local_expert_ops, local_sc6_scale_ops, err)) return false;
                    local_sc6_accum.reset(S::kTotalExperts);
                } else {
                    local_expert_ops.resize(num_shards);
                    local_sc6_scale_ops.resize(num_shards);
                    for (auto& v : local_expert_ops) v.reserve(24576);
                    std::vector<ExpertStoreCopyOp> all_ops;
                    if (!collect_expert_copy_ops(ar, all_ops, err)) return false;
                    for (const auto& op : all_ops) {
                        local_expert_ops[op.shard].push_back(ExpertCopyOp{op.src_off, op.dst_off, op.nbytes});
                    }
                    for (auto& v : local_expert_ops) {
                        std::sort(v.begin(), v.end(), [](const ExpertCopyOp& a, const ExpertCopyOp& b) {
                            return a.file_off < b.file_off;
                        });
                    }
                }
                if (!pinned_experts.reserve_thp_host(static_cast<uint64_t>(S::kTotalExperts) * expert_layout.slot_bytes, err)) {
                    return false;
                }
            }
        }
        const auto& expert_ops_by_shard = reuse_pre_thp ? pre->expert_ops_by_shard : local_expert_ops;
        const auto& sc6_scale_ops_by_shard = reuse_pre_thp ? pre->sc6_scale_ops_by_shard : local_sc6_scale_ops;
        Sc6PackAccum& sc6_accum = reuse_pre_thp ? pre->sc6_accum : local_sc6_accum;
        const auto& expert_shard_done = reuse_pre_thp ? pre->expert_shard_done : local_expert_done;

        // Allocate dense VRAM arena + VRAM staging + double-buffered 16 MiB pinned host stager.
        ops::q6_unregister_bitplane(lm_head.blocks);
        lm_head = {};
        if (!dense_vram.init(plan.dense_vram_bytes, err)) return false;

        double dense_gpu_sec = 0.0;
        {
            VramArena staging;
            if (!dense_bf16) {
                const uint64_t max_bf16_bytes =
                    static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096 + lora_staging_bytes;
                if (!staging.init(max_bf16_bytes, err)) return false;
            } else if (lora.is_loaded()) {
                if (!staging.init(lora_staging_bytes, err)) return false;
            }
            PinnedH2DStager stager;
            stager.init();
            StagingUploader up{ar, dense_vram, staging, dense_bf16, lora.is_loaded() ? &lora : nullptr, &stager};

            const uint32_t num_threads = std::min<uint32_t>(12, std::max<uint32_t>(1, std::thread::hardware_concurrency()));
            uint8_t* const exp_base = ram_experts ? pinned_experts.host_base() : nullptr;
            // Pre-size dense_buf ONCE to the largest shard's dense span (<= 2 GiB, 2 MiB THP-aligned)
            // so we never reallocate or re-fault pages between shards.
            uint64_t max_dense_buf = 0;
            for (uint32_t s = 0; s < num_shards; ++s) {
                uint64_t sb = 0;
                for (const auto& dt : dense_by_shard[s]) sb += align_up(dt.info->nbytes, 64);
                if (sb <= (2ull << 30) && sb > max_dense_buf) max_dense_buf = sb;
            }
            RawAlignedBuf dense_buf;
            if (max_dense_buf > 0) (void) dense_buf.ensure(max_dense_buf);

            for (uint32_t s = 0; s < num_shards; ++s) {
                const bool need_embed = (!embed_already_loaded && emb_info->shard_index == s);
                const auto& dtasks = dense_by_shard[s];
                const bool has_exp_ops = ram_experts && (!expert_ops_by_shard[s].empty() ||
                                                         (use_sc6 && !sc6_scale_ops_by_shard[s].empty()));
                const bool need_experts = (ram_experts && !expert_shard_done[s] && has_exp_ops);
                if (!need_embed && dtasks.empty() && !need_experts) continue;

                const auto ts_sh0 = Clock::now();
                // 1. Read shard s's dense tensors via 6-thread O_DIRECT pread (~5.3 GB/s, 0 OS page cache)
                //    into a reusable uninitialized host buffer so GPU upload/quantize runs at full PCIe speed.
                std::vector<uint64_t> dense_buf_offs(dtasks.size(), 0ull);
                bool have_dense_buf = false;
                if (!dtasks.empty()) {
                    uint64_t total_db = 0;
                    for (size_t i = 0; i < dtasks.size(); ++i) {
                        dense_buf_offs[i] = total_db;
                        total_db += align_up(dtasks[i].info->nbytes, 64);
                    }
                    if (total_db <= (2ull << 30) && dense_buf.ensure(total_db)) {
                        std::vector<CopySpan> dense_spans;
                        dense_spans.reserve(dtasks.size());
                        for (size_t i = 0; i < dtasks.size(); ++i) {
                            dense_spans.push_back(CopySpan{dtasks[i].info->file_offset,
                                                           dense_buf.ptr + dense_buf_offs[i],
                                                           dtasks[i].info->nbytes});
                        }
                        if (!read_spans_parallel(ar, s, direct_io_ple, dense_spans, num_threads, err)) return false;
                        have_dense_buf = true;
                    }
                }

                // 2. Stream shard s's embed_tokens + experts via 6-thread O_DIRECT pread CONCURRENTLY
                //    with GPU uploading & quantizing dense_buf into dense_vram!
                std::thread io_pack_thread;
                std::string pack_err;
                bool pack_ok = true;
                if (need_embed || need_experts) {
                    const bool has_sc6_scales = (need_experts && use_sc6 && !sc6_scale_ops_by_shard[s].empty());
                    std::vector<uint8_t> raw_scales;
                    std::vector<uint64_t> raw_offs;
                    std::vector<CopySpan> bg_spans;
                    bg_spans.reserve((need_embed ? 1u : 0u) +
                                     (need_experts ? expert_ops_by_shard[s].size() : 0u) +
                                     (has_sc6_scales ? sc6_scale_ops_by_shard[s].size() : 0u));
                    if (need_embed) {
                        bg_spans.push_back(CopySpan{emb_info->file_offset,
                                                    reinterpret_cast<uint8_t*>(host_embed_tokens.data()),
                                                    emb_info->nbytes});
                    }
                    if (need_experts) {
                        for (const auto& op : expert_ops_by_shard[s]) {
                            bg_spans.push_back(CopySpan{op.file_off, exp_base + op.dst_off, op.nbytes});
                        }
                        if (has_sc6_scales) {
                            const auto& sops = sc6_scale_ops_by_shard[s];
                            raw_offs.resize(sops.size());
                            uint64_t total_sc = 0ull;
                            for (size_t i = 0; i < sops.size(); ++i) {
                                raw_offs[i] = total_sc;
                                total_sc += sops[i].nbytes;
                            }
                            raw_scales.resize(static_cast<size_t>(total_sc));
                            for (size_t i = 0; i < sops.size(); ++i) {
                                bg_spans.push_back(CopySpan{sops[i].file_off, raw_scales.data() + raw_offs[i], sops[i].nbytes});
                            }
                            std::sort(bg_spans.begin(), bg_spans.end(), [](const CopySpan& a, const CopySpan& b) {
                                return a.file_off < b.file_off;
                            });
                        }
                    }
                    io_pack_thread = std::thread(
                        [&, s, has_sc6_scales, spans = std::move(bg_spans),
                         rscales = std::move(raw_scales), roffs = std::move(raw_offs)]() mutable {
                            pack_ok = read_spans_parallel(ar, s, direct_io_ple, spans, num_threads, pack_err);
                            if (pack_ok && has_sc6_scales) {
                                pack_sc6_scale_ops_parallel(sc6_scale_ops_by_shard[s], rscales.data(), &roffs,
                                                            exp_base, sc6_accum, num_threads);
                            }
                        });
                }

                const auto td0 = Clock::now();
                bool dense_ok = true;
                for (size_t i = 0; i < dtasks.size(); ++i) {
                    const auto& dt = dtasks[i];
                    const uint8_t* ptr_ov = have_dense_buf ? (dense_buf.ptr + dense_buf_offs[i]) : nullptr;
                    switch (dt.kind) {
                        case DenseKind::Q6:
                            dense_ok = up.load_q6_quant(dt.name, dt.rows, dt.cols, *dt.dst_q6, err, ptr_ov);
                            break;
                        case DenseKind::Q6Nvfp4:
                            dense_ok = up.load_q6_as_nvfp4(dt.name, dt.rows, dt.cols, *dt.dst_q6, err, ptr_ov);
                            break;
                        case DenseKind::FP8:
                            dense_ok = up.load_fp8_quant(dt.name, dt.rows, dt.cols, *dt.dst_fp8, err, ptr_ov);
                            break;
                        case DenseKind::Fp8Nvfp4:
                            dense_ok = up.load_fp8_as_nvfp4(dt.name, dt.rows, dt.cols, *dt.dst_fp8, err, ptr_ov);
                            break;
                        case DenseKind::Fp8Q6256:
                            dense_ok = up.load_fp8_as_q6_256(dt.name, dt.rows, dt.cols, *dt.dst_fp8, err, ptr_ov);
                            break;
                        case DenseKind::MXFP8:
                            dense_ok = up.load_mxfp8_quant(dt.name, dt.rows, dt.cols, *dt.dst_mxfp8, err, ptr_ov);
                            break;
                        case DenseKind::MxFp8Nvfp4:
                            dense_ok = up.load_mxfp8_as_nvfp4(dt.name, dt.rows, dt.cols, *dt.dst_mxfp8, err, ptr_ov);
                            break;
                        case DenseKind::BF16Raw:
                            dense_ok = up.load_bf16_raw(dt.name, *dt.dst_bf16, err, ptr_ov);
                            break;
                        case DenseKind::F32Vec:
                            dense_ok = up.load_f32_vec(dt.name, dt.f32_xform, *dt.dst_f32, err, ptr_ov);
                            break;
                    }
                    if (!dense_ok) break;
                }
                dense_gpu_sec += std::chrono::duration<double>(Clock::now() - td0).count();

                if (io_pack_thread.joinable()) io_pack_thread.join();
                if (!have_dense_buf) {
                    ar.unmap_shard(s, /*evict_page_cache=*/true);
                }
                const double sh_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts_sh0).count();
                if (load_profile_enabled()) {
                    std::fprintf(stderr,
                                 "[load-prof] shard %u: wall=%.0fms (dense_tasks=%zu need_emb=%d need_exp=%d)\n",
                                 s, sh_ms, dtasks.size(), need_embed ? 1 : 0, need_experts ? 1 : 0);
                }
                if (!dense_ok) return false;
                if (!pack_ok) {
                    err = pack_err;
                    return false;
                }
            }
            dense_buf.release();

            if (lora.is_loaded()) {
                if (!lora.maybe_merge_cpu(host_embed_tokens.data(), "model.language_model.embed_tokens.weight",
                                          S::kVocabSize, S::kHiddenSize, err)) {
                    return false;
                }
            }
            const auto ts0 = Clock::now();
            if (!cuda_sync(err)) return false;
            stager.release();
            dense_gpu_sec += std::chrono::duration<double>(Clock::now() - ts0).count();

            if (lora.is_loaded()) {
                if (!lora.verify_all_applied(err)) return false;
                lora_loaded = true;
                lora_rank = lora.config().r;
                lora_alpha = lora.config().lora_alpha;
                lora_effective_scale = lora.default_effective_scale();
                lora_merged_pairs = static_cast<uint32_t>(lora.applied_count());
                lora_total_pairs = static_cast<uint32_t>(lora.pair_count());
                lora_merge_sec = lora.merge_sec();
                lora_base_model = lora.config().base_model_name_or_path;
                lora.close();
                std::fprintf(stderr,
                             "[extensa] lora=%s r=%u alpha=%.4g scale=%.4g merged=%u/%u in %.2fs\n",
                             lora_dir.c_str(), lora_rank, static_cast<double>(lora_alpha),
                             static_cast<double>(lora_effective_scale),
                             lora_merged_pairs, lora_total_pairs, lora_merge_sec);
            }
        }  // staging VRAM (~972 MiB) & pinned stager released here!

        const double stream_sec = std::chrono::duration<double>(Clock::now() - t_stream0).count();
        const auto t_pin0 = Clock::now();
        if (!ram_experts) {
            if (!map_expert_store(model_dir, ar, err)) return false;
        } else {
            uint8_t* const exp_base = pinned_experts.host_base();
            if (use_sc6) {
                finalize_sc6_metadata(exp_base, sc6_accum, expert_cpu_only, sc6_outlier_scales_, sc6_outlier_count);
                std::fprintf(stderr,
                             "[extensa] SC6 lossless 6-bit scales active: %u/%u experts packed (%u cpu-only outliers, -48 KiB/slot)\n",
                             S::kTotalExperts - sc6_outlier_count, S::kTotalExperts, sc6_outlier_count);
            } else {
                for (uint64_t slot_idx = 0; slot_idx < S::kTotalExperts; ++slot_idx) {
                    std::memset(exp_base + slot_idx * S::kExpertSlotBytes + S::kMetaOff + offsetof(ExpertMeta, pad),
                                0, sizeof(ExpertMeta::pad));
                }
            }
            constexpr uint64_t kPinHeadroomBytes = 2560ull << 20;  // Leave ~2.5 GiB OS headroom
            if (!pinned_experts.finalize_thp_pin(/*gpu_mapped=*/true, err, kPinHeadroomBytes,
                                                 UINT64_MAX, 512ull << 20, /*already_populated=*/true)) {
                return false;
            }
            if (pinned_experts.is_partially_pinned()) {
                std::fprintf(stderr,
                             "[extensa] partial 2 MiB THP expert pin active: %.2f / %.2f GiB pinned (%u slabs)\n",
                             static_cast<double>(pinned_experts.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(pinned_experts.capacity()) / (1024.0 * 1024.0 * 1024.0),
                             pinned_experts.pinned_slab_count());
            }
            lock_expert_tail(pinned_experts);
        }
        const double pin_sec = std::chrono::duration<double>(Clock::now() - t_pin0).count();
        if (load_profile_enabled()) {
            std::fprintf(stderr, "[load-prof] load: stream=%.0fms (dense_gpu=%.0fms) pin=%.0fms\n",
                         stream_sec * 1000.0, dense_gpu_sec * 1000.0, pin_sec * 1000.0);
        }
        ar.close();

        // Report dense GPU work vs remaining overlapped expert+pin wall time so dense+experts = total load wall time.
        dense_load_sec = std::min(dense_gpu_sec, stream_sec);
        experts_load_sec = std::max(0.0, stream_sec - dense_load_sec) + pin_sec;
    }

    // 5. Dynamically size and allocate the Unified VRAM Expert Cache from live free VRAM.
    // Stage 4 R1: When `defer_expert_cache == true`, Qwen4Engine::init() calls allocate_expert_cache()
    // AFTER runtime_vram_ and blas_ are allocated, reclaiming ~162+ MiB of blind reserve slack!
    if (!defer_expert_cache) {
        const uint64_t runtime_reserve = plan.gdn_state_vram_bytes + plan.qsa_kv_vram_bytes +
                                         plan.workspace_vram_bytes + plan.headroom_vram_bytes +
                                         extra_vram_reserve_bytes;
        if (!allocate_expert_cache(ctx_tokens, runtime_reserve, err)) return false;
    }
    return true;
}

// Default path: pack all 10,240 NVFP4 routed experts into host RAM ONE shard at a time:
//    - Keeps peak OS page-cache usage at ~1 shard (~3-4 GiB) instead of ~18 GiB at once,
//      eliminating swap thrash when waking on a busy 32 GB laptop.
//    - Sorts copies by file_offset so NVMe reads are strictly sequential within each shard.
bool Qwen4Weights::pack_experts_in_ram(SafeTensorsArchive& ar, uint64_t arena_bytes, std::string& err) {
    using S = Qwen4A3BShape;
    const bool use_sc6 = expert_layout.sc6;
    const uint64_t eff_arena = std::max<uint64_t>(arena_bytes, static_cast<uint64_t>(S::kTotalExperts) * expert_layout.slot_bytes);
    constexpr uint64_t kPinHeadroomBytes = 2560ull << 20;  // Leave ~2.5 GiB OS headroom
    if (!pinned_experts.init(eff_arena, /*gpu_mapped=*/true, err, kPinHeadroomBytes)) return false;
    if (pinned_experts.is_partially_pinned()) {
        std::fprintf(stderr,
                     "[extensa] partial 2 MiB THP expert pin active: %.2f / %.2f GiB pinned (%u slabs)\n",
                     static_cast<double>(pinned_experts.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(pinned_experts.capacity()) / (1024.0 * 1024.0 * 1024.0),
                     pinned_experts.pinned_slab_count());
    }
    lock_expert_tail(pinned_experts);

    std::vector<std::vector<ExpertCopyOp>> ops_by_shard(ar.shards().size());
    std::vector<std::vector<Sc6ScaleCopyOp>> sc6_scale_ops(ar.shards().size());
    Sc6PackAccum sc6_accum;
    if (use_sc6) {
        if (!collect_sc6_expert_ops(ar, ops_by_shard, sc6_scale_ops, err)) return false;
        sc6_accum.reset(S::kTotalExperts);
    } else {
        for (auto& v : ops_by_shard) v.reserve(24576);
        std::vector<ExpertStoreCopyOp> all_ops;
        if (!collect_expert_copy_ops(ar, all_ops, err)) return false;
        for (const auto& op : all_ops) {
            ops_by_shard[op.shard].push_back(ExpertCopyOp{op.src_off, op.dst_off, op.nbytes});
        }
    }

    const uint32_t num_threads = std::min<uint32_t>(12, std::max<uint32_t>(1, std::thread::hardware_concurrency()));
    uint8_t* const exp_base = pinned_experts.host_base();

    for (uint32_t s = 0; s < ops_by_shard.size(); ++s) {
        auto& ops = ops_by_shard[s];
        const auto& sops = sc6_scale_ops[s];
        if (ops.empty() && sops.empty()) continue;
        if (!use_sc6) {
            std::sort(ops.begin(), ops.end(), [](const ExpertCopyOp& a, const ExpertCopyOp& b) {
                return a.file_off < b.file_off;
            });
        }

        if (!ar.map_shard(s, err)) return false;
        const uint8_t* const shard_base = ar.shards()[s].mapped;
        if (!shard_base) {
            err = "unmapped shard " + std::to_string(s);
            return false;
        }

        if (!ops.empty()) {
            copy_expert_ops_parallel(shard_base, exp_base, ops, num_threads);
        }
        if (use_sc6 && !sops.empty()) {
            pack_sc6_scale_ops_parallel(sops, shard_base, nullptr, exp_base, sc6_accum, num_threads);
        }

        // Immediately evict this shard from OS page cache before mapping the next shard!
        ar.unmap_shard(s);
    }

    if (use_sc6) {
        finalize_sc6_metadata(exp_base, sc6_accum, expert_cpu_only, sc6_outlier_scales_, sc6_outlier_count);
        std::fprintf(stderr,
                     "[extensa] SC6 lossless 6-bit scales active: %u/%u experts packed (%u cpu-only outliers, -48 KiB/slot)\n",
                     S::kTotalExperts - sc6_outlier_count, S::kTotalExperts, sc6_outlier_count);
    } else {
        // Zero the 232-byte metadata padding tail of each expert slot.
        for (uint64_t slot_idx = 0; slot_idx < S::kTotalExperts; ++slot_idx) {
            std::memset(exp_base + slot_idx * S::kExpertSlotBytes + S::kMetaOff + offsetof(ExpertMeta, pad),
                        0, sizeof(ExpertMeta::pad));
        }
    }
    return true;
}

// Opt-in `--expert-store mmap`: reuse <model_dir>/.extensa-expert-store.bin when its header, fingerprint and
// spot-check match the shards, otherwise build it once (bounded RSS, tmp + rename), then map it read-only.
bool Qwen4Weights::map_expert_store(const std::string& model_dir, const SafeTensorsArchive& ar, std::string& err) {
    ExpertStoreSpec spec;
    if (!build_expert_store_spec(ar, spec, err)) return false;
    uint64_t fingerprint = 0;
    if (!expert_store_fingerprint(spec, fingerprint, err)) return false;
    expert_store_path = expert_store.path.empty() ? expert_store_default_path(model_dir, fingerprint) : expert_store.path;

    std::string why;
    expert_store_built = false;
    if (!expert_store_is_valid(expert_store_path, spec, fingerprint, why)) {
        std::fprintf(stderr, "[extensa] expert store %s: %s\n", expert_store_path.c_str(), why.c_str());
        if (!expert_store_build(expert_store_path, spec, fingerprint, /*num_threads=*/4, err)) return false;
        if (!expert_store_is_valid(expert_store_path, spec, fingerprint, why)) {
            err = "expert store failed validation right after building: " + why;
            return false;
        }
        expert_store_built = true;
    }

    // MADV_RANDOM by default: expert misses touch scattered 1.69 MiB slots, and readahead around a fault
    // (up to read_ahead_kb, 8 MiB on WSL2) mostly fetches neighbouring experts that are never used.
    // One-shot bulk reads (warm-cache hydration) ask for readahead explicitly via advise_willneed().
    MapAdvice advice = MapAdvice::Random;
    const char* advice_name = "random";
    if (const char* env = std::getenv("EXTENSA_EXPERT_STORE_MADV")) {
        const std::string v = env;
        if (v == "normal") {
            advice = MapAdvice::Normal;
            advice_name = "normal";
        } else if (v == "sequential") {
            advice = MapAdvice::Sequential;
            advice_name = "sequential";
        } else if (v != "random") {
            err = "invalid EXTENSA_EXPERT_STORE_MADV '" + v + "' (expected normal, random or sequential)";
            return false;
        }
    }
    if (!pinned_experts.init_file_backed(expert_store_path, kExpertStoreHeaderBytes, spec.payload_bytes(), advice, err)) {
        return false;
    }
    std::fprintf(stderr, "[extensa] expert store: mapped %s (%.2f GiB, %s, madvise=%s)\n", expert_store_path.c_str(),
                 static_cast<double>(spec.payload_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 expert_store_built ? "built" : "reused", advice_name);
    return true;
}

bool Qwen4Weights::allocate_expert_cache(uint32_t ctx_tokens,
                                         uint64_t headroom_bytes,
                                         std::string& err,
                                         bool q4_kv_override) {
    using S = Qwen4A3BShape;
    expert_cache_slots = 0;
    const uint64_t slot_bytes = expert_layout.slot_bytes;
    uint64_t free_now = 0, total_now = 0;
    if (!query_vram_usage(free_now, total_now, err)) return false;
    if (free_now <= headroom_bytes + slot_bytes) {
        return true;
    }
    const uint64_t cache_pool = free_now - headroom_bytes;
    // Allow surplus slots above kTotalExperts for elastic KV pages on 24-32 GB+ GPUs (0 expert evictions!).
    const uint64_t max_kv_pages = (static_cast<uint64_t>(ctx_tokens) + 1023ull) / 1024ull;
    const uint64_t slots_per_kv_page = (q4_kv || q4_kv_override) ? 4ull : 7ull;
    const uint64_t max_pool_slots = S::kTotalExperts + max_kv_pages * slots_per_kv_page;
    uint32_t target_slots = static_cast<uint32_t>(std::min<uint64_t>(cache_pool / slot_bytes, max_pool_slots));
    if (const char* env_max = std::getenv("EXTENSA_MAX_VRAM_SLOTS")) {
        const int v = std::atoi(env_max);
        if (v >= 0) target_slots = std::min<uint32_t>(target_slots, static_cast<uint32_t>(v));
    }
    // Retry with small step-down (-4 slots) if fragmented cudaMalloc declines the exact boundary
    while (target_slots > 0u) {
        std::string aerr;
        if (expert_cache_vram.init(static_cast<uint64_t>(target_slots) * slot_bytes, aerr)) {
            expert_cache_slots = target_slots;
            return true;
        }
        if (target_slots <= 8u) {
            err = aerr;
            return false;
        }
        target_slots -= 4u;
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
