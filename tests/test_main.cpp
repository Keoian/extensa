#include "test_common.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_w1_cpu.hpp"
#include "test_w2_sc6.hpp"
#include "test_w2_spec.hpp"
#include "test_spec_iso.hpp"
#include "test_moe_skip.hpp"
#include "test_w2_lmhead.hpp"
#include "test_w2_prefill.hpp"
#endif

#include <cstring>

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }

    // Pure CPU-only unit, security, adversarial & loopback HTTP tests (safe in GPU-less CI & ASan/UBSan).
    test_json();
    test_platform_compat_and_async_store();
    test_tool_calling();
    test_streaming_tool_call_parser();
    test_tool_choice_runner();
    test_anthropic_protocol();
    test_http_transport_helpers();
    test_p1_cpu_topology_physical_cores();
    test_p1_iouring_timeout_and_pread_fallback();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_p1_ple_cache_layout();
    test_qwen4_vram_kv_auto_fit();
    test_track_bc_stoch_tree_tvd_cpu();
    extensa::tests::test_spec_iso_tables_and_rule();
    extensa::tests::test_spec_cost_linear();
    extensa::tests::test_spec_defx();
    extensa::tests::test_spec_acc();
    extensa::tests::test_moe_skip_policy();
#endif
    test_stop_sequence_filter_and_host_mem();
    test_top3_radix_prefix_cache();
    test_phase6_disk_prefix_cache();
    test_top3_json_schema_grammar();
    test_track_a_security_and_protocols();

    if (cpu_only) {
        std::printf("ALL EXTENSA CPU-ONLY UNIT TESTS PASSED!\n");
        return 0;
    }

    test_fp8_quant_gpu();
    test_mxfp8_shared_expert_gpu();
    test_expert_store_file_backed_arena();
    test_stage1_fixes();
    test_phase11_auto_config();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_stage2_stochastic_gpu_and_block_verify();
    test_track_bc_stoch_tree_gpu_parity();
    test_stage3_serial_gpu_kernels();
    test_stage4_r4_immutable_conv_ple_and_blas_ws();
    test_stage5_cpu_moe_and_device_plan();
    extensa::tests::run_w1_cpu_tests_and_microbench();
    extensa::test_w2_sc6::run_all_w2_sc6_tests();
    extensa::tests::run_w2_spec_tests();
    extensa::tests::run_w2_lmhead_tests_and_microbench();
    extensa::tests::run_w2_prefill_tests_and_microbench();
    test_stage6_sam_v16_and_vram_idx_pool();
    test_top3_vk_igpu_nvfp4_parity();
    test_top3_branching_tree_verify();
    test_stream_aux_overlapped_gdn_commit();
    test_phase2_kernels_parity();
    test_phase4_dflash2_kernels();
    test_phase6_kernels();
    test_phase8_elastic_paged_kv();
    test_phase9_draft_gather_and_gpu_selector();
    test_phase9b_microkernels();
    test_phase10_indexer_128k();
    test_phase11_gpu_rep_penalty_philox_and_verify_ple();
    test_gdn_wy_prefill_parity_and_bench();
    test_int4_kv_and_fp8_qsa_parity();
    test_phase5_kernel_floor_and_pdl();
    test_phase3_decode_spec_promo_and_partial_pin();
    test_phase4_decode_pcie_split_and_inplace_promo();
    test_prefill_phase1_megabatch_hybrid_and_ple();
    test_prefill_phase2_fp4_tc_hc_and_qsa();
    test_prefill_phase7a_fp8_dense_gemm();
    test_prefill_phase7c_dense_floor_kernels();
    test_v08_b3_b7_vram_cache_parity();
    test_blackwell_graph_d3_d5_parity();
    test_tail_graph_exec_update_memcmp();
    test_prefill_qsa_gdn_v4();
    test_qwen4_vision_and_multimodal();
    test_qwen4_npu_vision();
    test_qwen4_lora_config_and_synthetic_merge();
    test_real_qwen4_lora_adapter();
    test_real_qwen4_metadata_and_tokenizer();
    test_real_expert_store_parity();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
    test_inkling2_shape_and_schedule();
    test_inkling2_kernels_parity();
    test_inkling2_softcap_moe_gpu_cpu_parity();
    test_real_inkling2_metadata_and_tokenizer();
#endif
    std::printf("ALL EXTENSA UNIT TESTS PASSED!\n");
    return 0;
}

