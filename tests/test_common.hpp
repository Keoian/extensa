#pragma once

#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
#include "extensa/models/inkling2_mini/config.hpp"
#include "extensa/models/inkling2_mini/engine.hpp"
#include "extensa/models/inkling2_mini/ops.hpp"
#include "extensa/models/inkling2_mini/shape.hpp"
#include "extensa/models/inkling2_mini/weights.hpp"
#endif
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif


inline uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

void test_json();
void test_fp8_quant_gpu();
void test_expert_store_file_backed_arena();
void test_stop_sequence_filter_and_host_mem();
void test_stage1_fixes();
void test_top3_radix_prefix_cache();
void test_phase6_disk_prefix_cache();
void test_phase11_auto_config();
void test_top3_json_schema_grammar();
void test_tool_calling();
void test_streaming_tool_call_parser();
void test_tool_choice_runner();
void test_anthropic_protocol();
void test_http_transport_helpers();
void test_track_a_security_and_protocols();
void test_p1_cpu_topology_physical_cores();
void test_p1_iouring_timeout_and_pread_fallback();
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_p1_ple_cache_layout();
void test_qwen4_vram_kv_auto_fit();
#endif
void test_platform_compat_and_async_store();
void test_mxfp8_shared_expert_gpu();
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_expert_store_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_metadata_and_tokenizer();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase2_kernels_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase4_dflash2_kernels();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase6_kernels();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase8_elastic_paged_kv();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase9_draft_gather_and_gpu_selector();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase9b_microkernels();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase10_indexer_128k();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase11_gpu_rep_penalty_philox_and_verify_ple();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage2_stochastic_gpu_and_block_verify();
void test_track_bc_stoch_tree_tvd_cpu();
void test_track_bc_stoch_tree_gpu_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage3_serial_gpu_kernels();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage4_r4_immutable_conv_ple_and_blas_ws();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage5_cpu_moe_and_device_plan();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage6_sam_v16_and_vram_idx_pool();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_top3_vk_igpu_nvfp4_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_top3_branching_tree_verify();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_qwen4_vision_and_multimodal();
void test_qwen4_npu_vision();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stream_aux_overlapped_gdn_commit();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_qwen4_lora_config_and_synthetic_merge();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_lora_adapter();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_gdn_wy_prefill_parity_and_bench();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_int4_kv_and_fp8_qsa_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase5_kernel_floor_and_pdl();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase3_decode_spec_promo_and_partial_pin();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase4_decode_pcie_split_and_inplace_promo();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase1_megabatch_hybrid_and_ple();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase2_fp4_tc_hc_and_qsa();
void test_prefill_phase7a_fp8_dense_gemm();
void test_prefill_phase7c_dense_floor_kernels();
void test_v08_b3_b7_vram_cache_parity();
void test_blackwell_graph_d3_d5_parity();
void test_tail_graph_exec_update_memcmp();
void test_prefill_qsa_gdn_v4();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
void test_inkling2_shape_and_schedule();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
void test_inkling2_kernels_parity();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
void test_inkling2_softcap_moe_gpu_cpu_parity();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
void test_real_inkling2_metadata_and_tokenizer();
#endif
