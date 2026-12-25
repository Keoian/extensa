# Extensa Dead Ends & Verified Traps

A permanent graveyard of optimization ideas that look appealing on paper (or work on datacenter GPUs) but are **empirically verified regressions or non-wins** on Extensa's consumer GPU + hybrid DDR5 architecture (especially 115W RTX 5060 Laptop 8 GB).

**Rule:** Read this file before proposing or coding any kernel, stream-overlap, or scheduling change. Whenever a future lever fails its `A/B/B/A` kill line, append an entry here with the exact numbers and root cause so no session repeats the dead end.

---

## 1. Overlapping Memory-Bound Glue Kernels with Heavy Prefill GEMMs (Power-Capped 115W GPU)

- **Idea:** Launch small memory-bound glue kernels (norms, quantization, residual/HC ops, layout packs) on a secondary CUDA stream concurrently with large FP8/FP4 Tensor Core prefill GEMMs to hide tail latency.
- **Observed Result:** **-8% to -15% drop in GEMM SM clocks** on power-capped 115W RTX 5060 Laptop GPUs, erasing or inverting the expected overlap win.
- **Root Cause:** Under a strict 115W board power limit, large Tensor Core GEMMs already saturate the power envelope. Running concurrent GDDR7-heavy glue kernels draws memory-subsystem and SM power out of the same 115W cap, forcing the GPU boost governor to downclock every SM running the GEMM.
- **Rule:** Serialize memory-bound glue kernels cleanly around heavy prefill GEMMs (or fuse them into producer/consumer kernels). Only overlap **idle-DDR5 PCIe H2D DMA (`copy_stream_`)** with dense GPU compute — PCIe copy engines consume negligible power compared to GDDR7-saturated SM glue waves.

## 2. Predictive Next-Layer Expert Prefetch During DDR5-Saturated CPU Decode

- **Idea:** Predict or speculatively H2D-prefetch layer `L+1` MoE experts over PCIe during layer `L` decode so fewer experts miss on layer `L+1`.
- **Observed Result:** **-25% to -45% decode throughput regression** (`dsx` / hybrid CPU-miss decode regime).
- **Root Cause:** During hybrid decode, AVX-VNNI / AVX2 CPU worker threads computing uncached MoE experts already saturate the host DDR5 memory controllers. Issuing concurrent PCIe H2D reads from the same host RAM arena steals DDR5 bandwidth directly from the CPU miss threads on the critical path, stretching every layer's CPU join bubble far more than the speculative prefetch saves.
- **Rule:** Never run predictive/speculative H2D expert prefetch concurrently with active CPU MoE miss threads. Perform cache promotion copies only when DDR5 is idle (e.g. during GPU-only dense prefill compute, round boundaries, or event-guarded off-path swaps with bounded bandwidth).

## 3. Monolithic Single-Pass GDN Chunkwise WY Kernel on Consumer GeForce

- **Idea:** Fuse all GDN Chunk-64 WY preparation (`K @ K^T`, triangular solve, `W`/`U` formation) and the recurrent chunk scan (`Q @ S`, `W @ S`, `S += K^T @ V_new`, `Q @ K^T`) into one single-pass CUDA kernel to eliminate intermediate GDDR7 traffic.
- **Observed Result:** **0.73×–0.87× regression** on consumer GeForce GPUs (RTX 3060 / RTX 5070, Strata).
- **Root Cause:** Combining WY prep and recurrent scan in one kernel explodes register and shared-memory footprints simultaneously, collapsing SM occupancy and losing parallelism across chunks (Pass 1 is embarrassingly parallel across all `(chunk, v_head)` blocks, whereas Pass 2 is sequential across chunks per `v_head`).
- **Rule:** Always use the **2-pass prep + scan** architecture for GDN WY prefill: Pass 1 parallelizes across `(chunk, v_head)` to produce compact `W`/`U` tiles; Pass 2 streams chunks per `v_head` with `S[128][128]` kept register-resident in FP32 MMA accumulators.

## 4. Hand-Written SASS for FP8 Pack, `tanh`, and Simple Elementwise Ops

- **Idea:** Replace CUDA C++ / PTX intrinsics for FP8 E4M3 packing, `tanhf`, and standard elementwise math with hand-tuned SASS / binary patching.
- **Observed Result:** **0% meaningful gain**, high fragility across CUDA releases and architectures (`sm_61`, `sm_75`, `sm_86`, `sm_89`, `sm_120a`).
- **Root Cause:** Modern `nvcc` (CUDA 12.x/13.x) already emits optimal `cvt` / `MUFU.TANH` SASS sequences for standard intrinsics (`__nv_cvt_float_to_fp8`, `__tanhf`, fast-math PTX).
- **Rule:** Do not hand-write SASS for packing or transcendentals. Reserve inline PTX strictly for hardware instructions `nvcc` does not expose cleanly (e.g. Blackwell `sm_120a` `cvt.rn.f16x2.e2m1x2`, explicit `mma.sync` shapes, `cp.async`, or PDL grid-dependency controls).

## 5. Offline `cublasLt` Exhaustive Algorithm Search at Large-M Prefill

- **Idea:** Run an offline or startup autotuner sweeping all `cublasLtMatmulAlgoGetHeuristic` / exhaustive algorithms for large-M (`M >= 1024`) FP8/BF16 prefill GEMMs and cache the winning algorithm IDs on disk.
- **Observed Result:** Within **~1%** of default `cublasLt` heuristic selection at large-M prefill shapes.
- **Root Cause:** Large-M, power-capped dense prefill GEMMs on Blackwell are well-covered by NVIDIA's built-in `cublasLt` heuristics once an adequate workspace (e.g. `>= 32 MiB`) is provided; exhaustive search adds startup overhead, GPU-SKU cache invalidation complexity, and negligible real wall-clock gain.
- **Rule:** Use `cublasLt` heuristic selection with proper workspace sizing for large-M prefill GEMMs. Spend engineering time on higher-leverage structural wins (QSA indexer/sparse attention, GDN TC scan, MoE PCIe/Zipf overlap).

## 6. Offloading Dynamic MoE Decode or Synchronous DFlash2 Drafting to Intel NPU 3720 (Arrow Lake-H)

- **Idea:** Offload uncached Qwen4 MoE routed experts (`M=1..8` decode) or the 5-layer DFlash2 speculative drafter (`166 MiB` VRAM = `+98` expert slots) to the integrated Intel AI Boost NPU 3720 (`0x8086:0x7d1d`, 2 NCE tiles, `6.55 TFLOPS FP16` / `13.11 TOPS INT8`, `NPU_TURBO=YES` at `1566–1600 MHz`) on Core Ultra 7 255H to relieve CPU DDR5 or 8 GB GPU VRAM pressure.
- **Observed Result:**
  - **Dynamic MoE Decode (`M=1..8`):** **Hard NO-GO.** The NPU compiler rejects `f4e2m1` (NVFP4), `nf4`, and `bf16` natively. Dynamic runtime-weight (`PARAM`) `W4A16` collapses to **`0.37–0.40 GB/s`** (**`4.08–4.36 ms/expert`**) and `W8A16 PARAM` to `1.6–1.9 GB/s` (`1.68–1.95 ms/expert`). Even the only fast dynamic mode (`FP16 PARAM`, `6.29 MB/expert` = `64 GiB` for 10,240 experts, requiring CPU unpack into `zeMemAllocHost`) takes **`300–391 µs` for 1 expert** vs **`182–190 µs/layer` for all `3.4–5.1` missed experts combined** on `cpu_nvfp4.cpp` AVX-VNNI.
  - **Synchronous DFlash2 Drafting (`M=8`, 5L = 246.4M params):** **-11% to -16% net decode regression.** Best static-weight (`const`) 5L NPU body runs in **`4.09 ms`** (`W4A16 per-ch i4`) to **`4.53 ms`** (`W8A16`, `54.4 GB/s`) before SWA attention, `dyn_conv2`, `commit fc` (`0.65 ms`), and GPU `lm_head` → **`~5.8–6.8 ms/round`** vs **`1.72–3.12 ms/round`** on RTX 5060 (`+3.0–4.5 ms/round` slower), whereas reclaiming `+98` VRAM slots (`3195 → 3293`) saves only `~0.15–0.35 ms/round`. Async overlap also fails because tap L35 arrives too late (`~18.5 ms` into `23.3 ms` verify) and NPU DDR5 reads (`243 MB`) contend with L36–39 CPU MoE misses.
  - **Small Decode Ops (`M=1..8`):** Router `[256,2048]` (`182–191 µs`), QSA indexer `[640,2048]` (`186–310 µs`), and HC `[256,8192]` (`209–227 µs`) are all trapped behind the **`150.5 µs` median synchronous dispatch floor** (`144.9 µs` min, `87–97 µs` pipelined `Q=4`).
- **Root Cause:** NPU 3720's graph-compiled NCE pipeline requires static baked weights (`const`) for fast compressed `W4A16`/`W8A8` execution — dynamic `PARAM` quantized weights fall back to slow SHAVE paths — and `libze_intel_npu` does not support importing arbitrary `malloc`/`mmap` host pointers (`MemType::CPU_VA` unsupported; zero-copy requires `zeMemAllocHost`, while plain `posix_memalign` incurs a `~1.04 ms` hidden copy). Combined with a `~150 µs` per-infer dispatch floor and `~54–60 GB/s` host DDR5 ceiling, small dynamic per-layer decode shapes cannot beat AVX-VNNI CPU or 384 GB/s GDDR7 GPU.
- **Rule:** Never route dynamic MoE decode (`M=1..8`), synchronous DFlash2 drafting, or tiny per-layer decode projections to Intel NPU 3720. **What *does* work on NPU 3720:**
  - **Zero-VRAM async static-weight Vision ViT** (`W8A8` hits **`5.15–7.60 TOPS`** = 58% silicon peak, **`40.9 ms`** at `N=256` / **`141.2 ms`** at `N=1024` for all 27 blocks with **0 MiB VRAM borrowed and 0 expert evictions**, easily hidden behind text/PLE prefill or concurrent server decode) and other static-weight sidecars (embeddings, rerankers, VAD/ASR).
  - **Concurrent CPU + NPU aggregate DDR5 headroom:** Running the SoC-tile NPU alongside compute-tile AVX-VNNI CPU threads does *not* cannibalize bandwidth — it unlocks **`+16.3%`** (`16T`: `102.35 → 119.00 GB/s`) to **`+48.1%`** (`12T`: `78.34 → 115.99 GB/s`) higher aggregate DDR5 throughput (`+90.3%` at `6T`).

## 7. Causal Verify-Window Trimming (`EXTENSA_CAUSAL_TRIM=1`) Stacked with 8-CTA Streaming NVFP4 MoE on 8 GB GPUs

- **Idea:** Trim speculative verification batch size `V` dynamically (`V=2..8`) before the target forward pass based on prefix draft confidence (`EXTENSA_TRIM_TAU=0.25..0.45`) to reduce per-round CPU MoE misses (`v0.7.3` / `v08/spec-qw2`).
- **Observed Result:** **`-31.5 tok/s` regression** on RTX 5060 8 GB (`T=0.7`, 3 prompts, `MOE_STREAM8=1 + DRAFT_SHAPING=1`: **`183.72 tok/s`** with `CAUSAL_TRIM=0` vs **`152.27 tok/s`** at `tau=0.35`, `162.46 tok/s` at `tau=0.25`, `150.34 tok/s` at `tau=0.45`).
- **Root Cause:** Once `EXTENSA_MOE_STREAM8=1` executes 8-token GPU MoE hits via 8-CTA/SM Tensor Core MMA, dense layer weights (`Q6_32` GDN/QSA/HC/`lm_head`, ~8.3 ms/round fixed GDDR7 read floor) and GPU-resident MoE experts are already amortized across all `V=8` tokens at near-zero marginal GPU cost. Trimming `V` down to `2..4` still pays the full dense weight read floor while capping accepted tokens/round.
- **Rule:** Keep `EXTENSA_CAUSAL_TRIM=0` (opt-in) by default on 8 GB Blackwell GPUs; only consider enabling on CPU-bound regimes with much lower VRAM cache hit rates.

## 8. Enabling Per-Layer Pre-MoE CUDA Graphs (`EXTENSA_DECODE_GRAPH=1`) by Default on 8 GB GPUs

- **Idea:** Replay captured per-layer pre-MoE CUDA Graphs (`DecodeGraphManager`) during hybrid decode on 8 GB GPUs (`v0.7.3` / `v08/moe-decode`).
- **Observed Result:** At default 8 GB headroom (`--vram-headroom 64`, `vram_cache=3,247` slots), `cudaGraphInstantiate` hits **VRAM OOM** (`cudaGraphInstantiate failed: out of memory`). Raising `--vram-headroom 320` avoids OOM but regresses **`-10.5 tok/s`** (`178.09 → 167.59 tok/s` on 3-prompt `T=0.7`).
- **Root Cause:** On 8 GB VRAM, Extensa sizes the MoE expert cache right up to the headroom floor; reserving extra VRAM for CUDA graph driver metadata steals ~100+ hot MoE expert slots, increasing CPU misses far more than graph replay saves in CPU launch latency (which is already hidden behind GPU MoE / CPU join).
- **Rule:** Keep `EXTENSA_DECODE_GRAPH=0` by default on 8 GB GPUs; reserve `EXTENSA_DECODE_GRAPH=1` as opt-in for 16–96 GB GPUs (especially `all_vram` 24 GB+ where zero CPU misses expose kernel launch overhead).

## 9. Multi-Branch Stochastic Speculation Trees (`EXTENSA_STOCH_TREE=1`) at `V <= 8` on 8 GB GPUs

- **Idea:** Replace linear `V=8` DFlash2 verification with compact multi-branch trees (`T2`/`T3`, SpecTr-GBV) at `T=0.7` (`v0.7.3` / `v08/spec-qw2`, after fixing the 4-bit nibble inline GDN commit packing).
- **Observed Result:** **`-14%` net decode regression** on RTX 5060 8 GB (`128.74 → 110.61 tok/s`, `2.90 → 2.37 tok/round`, despite slightly lower per-round latency `22.55 → 21.44 ms/round`).
- **Root Cause:** With a tight `V <= 8` verification budget, spending slots on width (sibling branches) caps maximum tree depth to 2–4 tokens, cutting peak accepted length on medium/low-entropy spans while also disabling multi-token PCIe miss-splitting (`pcie_split=0.0/r`). Combined with `0.6/0.9` lossless draft shaping (`EXTENSA_DRAFT_SHAPING=1`), linear `V=8` strictly dominates at `T=0.7`.
- **Rule:** Keep `EXTENSA_STOCH_TREE=0` by default for `V <= 8` DFlash2 decode.

## 10. Fused Custom FP8-TC `hc` Prefill (`EXTENSA_PREFILL_HC_FP8TC=1`) vs `cublasLt` FP8 GEMM on 8.4K Prefill

- **Idea:** Replace `cublasLt` FP8 `hc.up` + separate SiLU/mix/quant prefill stages with a custom fused `BT=64, BD=64, BK=128` FP8-TC kernel (`v0.7.3` / `v08/prefill-moe`) to save `d_t_hc_gate_bf16` traffic.
- **Observed Result:** Standalone `B=512` L2-hot microbenchmark showed `1.20×` (`0.090 → 0.075 ms`), but live 8.4K 35B prefill regressed **`+25.5 to +36.3 ms`** (`hc: 338.9 → 375.2 ms` alone; `346.4 → 371.9 ms` stacked).
- **Root Cause:** On live 8.4K streaming prefill under 115W power limits and cold L2 across 40 layers, `cublasLt`'s Blackwell FP8 Tensor Core GEMM schedule outperforms the custom `BT=64` kernel's lower arithmetic intensity and register/SMEM footprint.
- **Rule:** Keep `EXTENSA_PREFILL_HC_FP8TC=0` (opt-in) by default; always validate standalone L2-hot microbenchmark wins on full 40-layer 8.4K prefill via interleaved A/B/B/A.

## 11. 2-Term Residual NVFP4 MoE Prefill (`EXTENSA_MOE_PREFILL_FP4_2TERM=1`) as Default on Blackwell

- **Idea:** Replace 1-term W4A4 NVFP4 prefill MoE (`fp4tc`) with 2-term residual activation quantization (`fp4_2term`, `10.6×` tighter standalone RMS vs W4A16) by default (`v0.7.3` / `v08/prefill-moe`).
- **Observed Result:** Live 8.4K 35B prefill regressed **`+55.2 to +61.6 ms`** (`moe: 419.5 → 481.1 ms` alone; `420.3 → 475.5 ms` stacked) while moving live 35B sparse KLD only `0.0226 → 0.0224` (existing 1-term `fp4tc` already beats the `0.025` KLD gate cleanly).
- **Root Cause:** Computing two NVFP4 activation terms doubles FP4 MMA instructions and activation quantization traffic across all 40 layers' routed MoE waves for negligible end-to-end KLD benefit when 1-term `fp4tc` is already well under `0.025`.
- **Rule:** Keep `EXTENSA_MOE_PREFILL_FP4_2TERM=0` by default (available as an opt-in high-precision prefill mode via `EXTENSA_MOE_PREFILL_FP4_2TERM=1`).

## 12. Pinning Fixed `V=8` via `EXTENSA_CAUSAL_ALPHA_FIX=1` on High-Entropy `T=0.7` Creative Decode

- **Idea:** Emit causal `alpha_hat(H_p)` in `dflash2_lazy_sample_kernel` and pin `V = max_V = 8` on stochastic rounds when `EXTENSA_CAUSAL_TRIM=0` (`sh/w1-spec-bugs`).
- **Observed Result:** Interleaved `A/B/B/A` on live RTX 5060 8 GB Creative `T=0.7` (`256 tok`) regressed **`-19.12 tok/s`** (`104.44 → 85.32 tok/s`, **`+3.52 ms/r`**: `17.56 → 21.09 ms/r`, `miss_cpu: 2.53 → 3.95 ms/r`, `AL: 1.82 → 1.79 t/r`).
- **Root Cause:** On high-entropy creative prose where acceptance is ~1.8 tok/round, pinning `V=8` on every round forces 8 tokens through MoE routing on low-confidence rounds where `SpecCostModel` otherwise trims `V=4..6`, adding `+1.42 ms/r` of extra CPU MoE misses and `+2.10 ms/r` of extra GPU/verify cost without raising accepted tokens/round.
- **Rule:** Keep `EXTENSA_CAUSAL_ALPHA_FIX=0` (opt-in) by default; never pin `V=8` unconditionally on high-entropy `T>0` rounds under CPU-offloaded MoE.

## 13. Dual-Stratum Counterfactual Shaping EMA (`EXTENSA_DUAL_SHAPING_EMA=1`) Over Fixed `0.60 / 0.90` Draft Shaping

- **Idea:** Re-enable the 7-warp counterfactual overlap EMA alongside `EXTENSA_DRAFT_SHAPING=1` over `{0.45..1.05}` stratified by `(p=0 vs p>=1) x (H<1.2 vs H>=1.2)` (`sh/w1-spec-bugs`).
- **Observed Result:** Interleaved `A/B/B/A` on live RTX 5060 Creative `T=0.7` showed **`-0.51 tok/s`** (`109.67 → 109.16 tok/s`, `1.93 → 1.92 tok/r`, `-0.08 ms/r`) — zero acceptance gain over fixed `0.60 / 0.90`.
- **Root Cause:** On short/medium interactive turns (256 tokens, ~130 rounds), the 4-cell EMA converges too slowly and adds per-round variance compared to fixed `0.60 / 0.90` shaping.
- **Rule:** Keep `EXTENSA_DUAL_SHAPING_EMA=0` (opt-in) by default unless a future controller proves `>= +0.08 tok/r` on live 6-prompt `T=0.7` `A/B/B/A`.

## 14. Early Async PLE Worker Thread (`EXTENSA_PLE_EARLY_SUBMIT=1`) During Short Decode Rounds

- **Idea:** Submit the PLE `io_uring` batch on a persistent worker thread before Layer 0 and reap before Layer 1 (`sh/w1-spec-bugs`).
- **Observed Result:** Interleaved `A/B/B/A` on live RTX 5060 Creative `T=0.7` regressed **`-1.09 tok/s`** (`110.93 → 109.84 tok/s`, **`+0.23 ms/r`**: `17.63 → 17.86 ms/r`, `ple_io: 0.61 → 0.64 ms/r`).
- **Root Cause:** Worker thread mutex/condvar wake latency plus contention with the 10-thread CPU MoE pool exceeded the small (~0.6 ms) NVMe PLE overlap window on warm decode turns.
- **Rule:** Keep `EXTENSA_PLE_EARLY_SUBMIT=0` (opt-in) by default; only revisit async PLE submission via zero-thread direct `io_uring_submit` on the main thread (no condvar wake).

## 15. Screened `T>0` Top-K `lm_head` & `lo2`-Only Incremental Rescore (`EXTENSA_LMHEAD_LO2_INC=1`, `EXTENSA_SCREENED_LMHEAD_TOPK=1`)

- **Idea:** Keep bit-exact screened `lm_head` (and a new `lo2`-only incremental rescore `EXTENSA_LMHEAD_LO2_INC=1`) enabled for `T>0` (`top_k > 1`) verification (`sh/w1-bw-dense`).
- **Observed Result:**
  - `EXTENSA_LMHEAD_LO2_INC=1` hit a 248K-vocab top-K corruption / segfault (`anchor_tok` out of range) on live 35B and was already slower than unscreened in microbench (`570.1 vs 556.1 us`).
  - Unscreened persistent 104-CTA `gemv_q6_lmhead_topk_batch` (`EXTENSA_SCREENED_LMHEAD_TOPK=0`) beat legacy screened `T>0` `lm_head` on live RTX 5060 `A/B/B/A` by **`-0.38 ms/r`** on Creative (`17.77 → 17.39 ms/r`, `+4.19 tok/s`) and **`-0.14 ms/r`** on Coding (`18.92 → 18.78 ms/r`), whereas greedy `T==0` argmax screened stayed slightly faster (`-0.09 ms/r`).
- **Root Cause:** For `top_k=40..64` at `T=0.7` across `B=8` tokens, survivor rates (~30%+) plus multi-kernel screening launch/scratch overhead cost more than a single streaming persistent pass over the 248K vocab.
- **Rule:** Default `EXTENSA_LMHEAD_LO2_INC=0` and `EXTENSA_SCREENED_LMHEAD_TOPK=0` (unscreened persistent top-K for `T>0`), while keeping `EXTENSA_SCREENED_LMHEAD=1` for greedy `T==0` argmax.

## 16. Blackwell `L1::no_allocate.L2::evict_first` Streaming Hints (`EXTENSA_STREAM_HINTS=1`) on Decode Q6/NVFP4 GEMVs

- **Idea:** Replace standard `ld.global` weight loads in `gemv_q6.cu`, `gemv_dense_nvfp4.cu`, and `gemv_moe_nvfp4.cu` with `L1::no_allocate.L2::evict_first` (`769` `LDG.E.NA` sites) to reduce L2 cache pollution (`sh/w1-bw-dense`).
- **Observed Result:** Interleaved `A/B/B/A` regressed **`+0.25 ms/r` GPU** (`13.81 → 14.06 ms/r`, `+0.20 ms/r` total) on deterministic `T=0` Coding and **`+0.13 ms/r`** on `T=0.7` Creative (`16.93 → 17.06 ms/r`).
- **Root Cause:** Bypassing L1 (`L1::no_allocate`) and adding per-load L2 cache-hint descriptors increases instruction pressure and drops intra-SM cache-line reuse across concurrent warps/CTAs on 26-SM `sm_120a`.
- **Rule:** Keep `EXTENSA_STREAM_HINTS=0` (opt-in) by default; verify any future cache-hint changes on deterministic `T=0` 40-layer live runs.

## 17. 52-CTA Dual-Residual FP8-TC Decode `hc_up` (`EXTENSA_HC_UP_FP8TC=1`)

- **Idea:** Replace the 64-CTA FP16-TC decode `hc.up` kernel with a 52-CTA dual-residual `QMMA.SF` FP8-TC kernel (`13.4 → 12.3 us` standalone microbench, `sh/w1-bw-dense`).
- **Observed Result:** Interleaved `A/B/B/A` on live 35B regressed GPU time on BOTH workloads: **`+0.07 ms/r` GPU** (`+0.52 ms/r` total) on `T=0.7` Creative and **`+0.04 ms/r` GPU** (`13.76 → 13.80 ms/r`) on deterministic `T=0` Coding.
- **Root Cause:** Dual-residual FP8 quantization (`amax_hi`/`amax_lo` + two `QMMA.SF` passes) across 80 cold-L2 calls/round on live 35B adds more SMEM/ALU overhead than 52-CTA wave alignment saves over the simpler FP16-TC `hc.up`.
- **Rule:** Keep `EXTENSA_HC_UP_FP8TC=0` (opt-in) by default.

## 18. Raising DFlash2 Drafter Precision to FP8 + FP16 KV (`EXTENSA_DF2_NVFP4_ALL=0 EXTENSA_DF2_KV_INT8=0`) on 8 GB VRAM

- **Idea:** Trade NVFP4/INT8 drafter compression for higher-precision FP8 weights + FP16 KV in DFlash2 to boost creative `T=0.7` acceptance.
- **Observed Result:** Costs **`-9` VRAM expert slots** (`3,252 → 3,243`) and regressed **`-3.65 tok/s`** (`107.97 → 104.32 tok/s`, `1.83 → 1.76 t/r`) on Part 2A Creative `A/B/B/A` (with Part 1's small positive delta within `T=0.7` seed variance).
- **Root Cause:** On 8 GB VRAM, every sacrificed expert slot raises CPU MoE misses while NVFP4+INT8 DFlash2 already matches FP8+FP16 acceptance within noise.
- **Rule:** Keep default `EXTENSA_DF2_NVFP4_ALL=1` and `EXTENSA_DF2_KV_INT8=1` (`3,252` VRAM slots).

## 19. Clustered Cauchy-Schwarz `lm_head` (`EXTENSA_LMHEAD_CLUSTER=1`) & Draft `SpecVocab` (`EXTENSA_DF2_SPECVOCAB=1`) on Live 248K `T>0`

- **Idea:** Partition `lm_head` (`V=248,320, H=2048`) into `C=4096` INT8 clusters with provable Cauchy-Schwarz residual radii (`9.0 MiB` VRAM, `2.61×` synthetic microbench) for target `T>0` top-K and DFlash2 `SpecVocab` draft `lm_head` (`sh/w2-lmhead-cluster`).
- **Observed Result:** On live RTX 5060 35B `T=0.7`, `EXTENSA_LMHEAD_CLUSTER=1` regressed **`+1.27 ms/r`** on Creative (`16.88 → 18.15 ms/r`, `107.42 → 93.34 tok/s`), **`+1.54 ms/r`** on Coding (`18.57 → 20.11 ms/r`), and cost **`-6` VRAM slots** (`3,346 → 3,340`). Adding `EXTENSA_DF2_SPECVOCAB=1` regressed an additional **`+1.52 ms/r`** (`18.15 → 19.67 ms/r`).
- **Root Cause:** Real Qwen4-35B `lm_head` weights have large intra-cluster residual L2 radii at `C=4096`, inflating surviving cluster counts at `B=8, top_k=40..64`, while non-permuted scatter reads break GDDR7 coalescing vs the sequential persistent Q6 top-K kernel (`1.56 ms/r`). For DFlash2, the frequency-sorted `40,960 + 1,024` shortlist already runs in `~0.15 ms`.
- **Rule:** Keep `EXTENSA_LMHEAD_CLUSTER=0` and `EXTENSA_DF2_SPECVOCAB=0` (opt-in) by default.

## 20. `DownPar=1` Wave-Aligned `stream8` Down (`EXTENSA_MOE_S8_WAVE_ALIGN=1`) on Live 35B Decode

- **Idea:** Change `nvfp4_grouped_down_stream8` from `DownPar=4` (512 thr, 2.46 waves) to `DownPar=1` (128 thr, 1-wave fit) to eliminate 26-SM wave quantization (`sh/w2-sc6-cpu`).
- **Observed Result:** Standalone `U=8, B=1` microbench won `+8.7%`, but live 35B deterministic `T=0` `A/B/B/A` regressed **`+0.67 ms/r`** (`17.65 → 18.31 ms/r`, `-14.94 tok/s`).
- **Root Cause:** On live batched decode (`U=12..18`, `B=4..8`), `DownPar=1` reduces per-CTA parallel expert throughput and increases CTA scheduling / activation reload overhead compared to `DownPar=4`.
- **Rule:** Keep `EXTENSA_MOE_S8_WAVE_ALIGN=0` (`DownPar=4`) by default (keeping the `STACK:0` spill fix in `gate_up_stream8`).

## 21. Single-Pass `K=4+3` AVX2 Microkernel (`EXTENSA_CPU_K43_MICRO=1`) on Live Hybrid Decode

- **Idea:** Use a fused 1-pass `K=4+(K-4)` AVX2 microkernel for `K=5..8` CPU MoE misses (`+7.7%` vs Wave 1 in cold 108 MiB `K=7` synthetic sweep, `sh/w2-sc6-cpu`).
- **Observed Result:** Live 35B deterministic `T=0` `A/B/B/A` regressed **`+0.40 ms/r`** (`17.43 → 17.83 ms/r`, `-6.09 tok/s`).
- **Root Cause:** Live speculative decode misses are dominated by `K <= 4` and small `K=5..6` groups where the larger `K=4+3` code/register footprint increases front-end / spill pressure on hybrid Arrow Lake-H cores vs Wave 1's compact `K=2..4` passes.
- **Rule:** Keep `EXTENSA_CPU_K43_MICRO=0` (opt-in) by default.

## 22. Fused GDN Tail Norm-Gate (`EXTENSA_GDN_FUSE_TAIL_NORM=1`) via Cross-CTA Atomic Arrival

- **Idea:** Fuse `gdn_out_norm_gate_v2` into `gdn_recurrent_window_f16` epilogue using `atom.acq_rel.gpu` last-CTA arrival + `ld.global.cg` (`-30` launches/r, `sh/w2-lmhead-cluster`).
- **Observed Result:** Live 35B deterministic `T=0` `A/B/B/A` regressed **`+0.37 ms/r`** (`17.36 → 17.73 ms/r`, `-8.09 tok/s`).
- **Root Cause:** Cross-CTA atomic synchronization and uncached `ld.global.cg` reloads across 4 CTAs/head stall the tail warp longer than launching the 100%-occupancy standalone `gdn_out_norm_gate_v2` (`0.055 ms` for 30L).
- **Rule:** Keep `EXTENSA_GDN_FUSE_TAIL_NORM=0` (opt-in) by default.

## 23. Blackwell `redux.sync.max.u32` Float-Isomorphism Warp Reductions (`EXTENSA_REDUX_F32=1`)

- **Idea:** Replace 5-step `shfl_xor` FP32 warp max reductions with IEEE-754 float↔u32 order-isomorphic `redux.sync.max.u32` (`1.36×` standalone microbench, `sh/w2-lmhead-cluster`).
- **Observed Result:** Live 35B deterministic `T=0` `A/B/B/A` regressed **`+0.29 ms/r`** (`17.50 → 17.79 ms/r`).
- **Root Cause:** On `sm_120a` (which lacks native `redux.f32`), the bit-flip `u32` sign-mask conversion instructions before and after `redux.sync.max.u32` add register/ALU overhead in hot kernels that outweighs saving 4 warp shuffles.
- **Rule:** Keep `EXTENSA_REDUX_F32=0` (opt-in) by default.

## 24. Blackwell L2 Persistence Pinning (`EXTENSA_L2_PIN=1`) for Decode Activation Arena

- **Idea:** Pin the `~4.5 MiB` decode activation arena via `cudaAccessPolicyWindow` inside RTX 5060's 32 MiB L2 (`sh/w2-sc6-cpu`).
- **Observed Result:** Live 35B deterministic `T=0` `A/B/B/A` regressed **`+0.14 ms/r`** at `4 MiB` (`17.55 → 17.70 ms/r`) and Creative was neutral/worse at `8 MiB`.
- **Root Cause:** Reserving a persistent L2 partition reduces available dynamic L2 capacity for streaming Q6/NVFP4 weights and KV pages without measurably improving hits on activations that already stay hot in L2 naturally.
- **Rule:** Keep `EXTENSA_L2_PIN=0` (opt-in) by default.

## 25. 78-CTA Wave-Aligned `hc_up` (`EXTENSA_HC_WAVE_ALIGN=1`)

- **Idea:** Change decode `hc_up` from 64 CTAs to `3 * 26 = 78` CTAs (`-0.007 ms/r` standalone, `sh/w2-lmhead-cluster`).
- **Observed Result:** Neutral/slight regression on live 35B (`+0.03 ms/r` `T=0`, `+0.19 ms/r` Creative).
- **Rule:** Keep `EXTENSA_HC_WAVE_ALIGN=0` (opt-in) by default.

## 26. `p=0 k_cand=40` Bilinear Expansion (`EXTENSA_DF2_P0_KCAND40=1`) & Causal `5+2` Tree (`EXTENSA_CAUSAL_6P2_TREE=1`)

- **Idea:** Expand DFlash2 `p=0` bilinear scoring from 16→40 candidates and branch to a `5+2` SpecTr-GBV tree when `H_0 > 2.0` (`sh/w2-spec-creative`).
- **Observed Result:** After fixing the `alpha_hat` `V=8` inflation bug, `EXTENSA_DF2_P0_KCAND40=1` regressed **`-3.56 tok/s`** on Creative (`107.20 → 103.64`) and **`-10.48 tok/s`** on Coding when stacked with `DF2_SLOT_SHAPING`; `EXTENSA_CAUSAL_6P2_TREE=1` regressed **`-3.44 tok/s` (`+1.13 ms/r`)** on Creative (`16.42 → 17.55 ms/r`, lifting `AL` only `+0.06` while forcing `V=8` on high-entropy rounds).
- **Root Cause:** On high-entropy creative prose (`H_0 > 2.0`), paying `+1.13 ms/r` to verify 8 tree nodes beats neither linear adaptive `V` nor `v0.7.3`'s `0.60 / 0.90` draft shaping; widening `p=0` to 40 candidates dilutes probability mass on short turns.
- **Rule:** Keep `EXTENSA_DF2_P0_KCAND40=0` and `EXTENSA_CAUSAL_6P2_TREE=0` (opt-in) by default.

## 27. `T_hc=512` Fused `QMMA.SF` Prefill `hc.up` (`EXTENSA_PREFILL_HC_QMMA_SF=1`) on Cold 9.36K Prefill

- **Idea:** Replace `cublasLt` FP8 `hc.up` with a custom `T_hc=512` `BM=128, BD=32` `QMMA.SF` fused `hc.up` kernel (`1.76×` standalone L2-hot microbench, `sh/w2-prefill-prefix`).
- **Observed Result:** Live 9.36K 35B prefill `A/B/B/A` regressed **`+15.0 ms` (`-40.4 tok/s`)** (`1.835s / 5100.1 → 1.850s / 5059.8 tok/s`).
- **Root Cause:** Same power-capped cold-L2 40-layer phenomenon as Dead End #10: `cublasLt` FP8 heuristics outperform the custom fused `hc.up` schedule on live streaming 9.36K prefill.
- **Rule:** Keep `EXTENSA_PREFILL_HC_QMMA_SF=0` (opt-in) by default (while keeping `EXTENSA_PREFILL_MOE_OPT=1`, which delivered `-70.0 ms` / `+192.0 tok/s` on the exact same 9.36K A/B/B/A!).

## 28. Stochastic Spec-Shaping Perturbations (`EXTENSA_ONLINE_SPEC_BIAS`, `EXTENSA_MOE_TAIL_MASK`, `EXTENSA_DF2_SLOT_SHAPING`)

- **Idea:** Layer 32 KB `OnlineSPEC` acceptance bias, lossless MoE tail masking (`tau=0.10`), and monotonic per-slot shaping on top of `v0.7.3`'s `0.60 / 0.90` `EXTENSA_DRAFT_SHAPING=1` (`sh/w2-spec-creative`).
- **Observed Result:** While isolated 2-run `T=0.7` probes showed trajectory variance spikes, full stacked 6-prompt and 3-prompt isolation (`CR/CO/C2`) showed every single lever regressed vs `KERNELS_ONLY` (`144.08 tok/s` 3-prompt mean): `+BIAS` `135.85` (`-8.23`), `+TAIL` `131.22` (`-12.86`), `+SHAPING` `138.93` (`-5.15`), all 3 stacked `136.51` (`-7.57`; 6-prompt mean `135.97` vs Wave 1 `148.90`).
- **Root Cause:** Under stochastic `T=0.7` rejection sampling, perturbing draft logits/tail masks changes the random trajectory and slightly degrades mean `AL` across diverse prompts compared to `v0.7.3`'s tuned `0.60 / 0.90` shaping. Also beware evaluating stochastic spec levers on 1–2 single-prompt runs because rejection-history trajectory drift creates `±10 tok/s` variance.
- **Rule:** Keep `EXTENSA_ONLINE_SPEC_BIAS=0`, `EXTENSA_MOE_TAIL_MASK=0`, and `EXTENSA_DF2_SLOT_SHAPING=0` (opt-in) by default; always gate stochastic spec levers across >= 6 prompts AND verify `ms/round` on deterministic `T=0`.

---

## sm_61 / GTX 1070 (Windows fork)

Entries 29-38 were measured on the fork's reference system: GTX 1070 8 GB (sm_61, no tensor cores, WDDM), Core
i5-12400, 32 GB RAM, Qwen4-35B-A3B NVFP4 + DFlash2. "Step" is the verify round time at equal window.

## 29. int4 KV Cache (`--kv-mode int4`) for Speed

- **Idea:** Use int4 KV instead of int8 to save VRAM and bandwidth at long context.
- **Observed Result:** Lossy: KL vs int8 0.135 (16K) and 0.100 (64K), top-1 88-90% (int8 vs int8: 0 and 100%). Controlled A/B at 64K: no faster (read 334 vs 326 tok/s).
- **Root Cause:** KV reads are not what limits speed here; prefill on sm_61 is compute-bound (SM busy 90-100%, VRAM bandwidth 18-24%).
- **Rule:** Keep int8 KV by default; use int4 only when the requested `--ctx` does not fit at int8, with a warning.

## 30. Fusing Small Verify Kernels into Their Neighbours

- **Idea:** Save launches by fusing small kernels: GDN conv preprocess into the GDN recurrent kernel's prologue, post-residual norm as a ticket-ordered prologue of the HC down kernel, GDN conv as the tail of the input Q6 GEMV, q8 quantize into the drafter's row-norm kernels.
- **Observed Result:** All exact, all slower. Conv + recurrent 896 -> 1036-1287 us per step; post_res_norm 340 -> 78 us but HC down 1571 -> 1918 us (net +85 us); GDN input + conv 3930 -> 4170 us at window 3; row-norm kernels +2.8 us each for 2.2 us saved.
- **Root Cause:** The extra CTAs or the per-wave prologue (serial DRAM latency, more registers, one more wave) cost more than the 3-8 us launch they replace.
- **Rule:** On sm_61 remove launch cost with CUDA graphs (per-layer verify graphs: step -1 to -4%), not with fusion.

## 31. Extra Streams for the q8 Copy and Promotion Copies (`EXTENSA_Q8_STREAM=1`, `EXTENSA_PROMO_STREAM=1`)

- **Idea:** Give the CPU-expert activation D2H and the expert promotion copies their own streams so neither queues behind the other on `copy_stream_`.
- **Observed Result:** Live A/B/B/A x2: step +1.9 / +0.7 / +1.4 / +1.6% at 1K / 16K / 64K / 128K (se ~0.4), write 0.985x (32 pairs).
- **Root Cause:** Under WDDM, extra streams cost more in submission and scheduling than the copy overlap saves. The host's wait for the q8 copy is mostly GPU work ahead of the router, not copy queueing.
- **Rule:** Kept opt-in, off by default.

## 32. Reworking the Verify-Window Cost Model for Long Context

- **Idea:** The chooser's online step-time line is steeper than the measured forced-window cost (4.6-6.3 vs 3.1-4.6 ms per verified token); use the measured line, the measured curve or a context-scaled slope.
- **Observed Result:** Exact greedy replay over 6,669 + 705 full-window rounds: -0.1 to +0.6% at every context from 1K to 264K. A hindsight-oracle window would give +13-14%.
- **Root Cause:** Tokens per step divided by step time is flat near its optimum, so the cost shape barely moves the choice. The steeper online slope is real: wide windows come on copy-like text with about 3x the CPU misses. The headroom is in predicting acceptance.
- **Rule:** Leave the cost model alone; work on acceptance prediction.

## 33. Verifying More Than 8 Drafted Tokens per Step

- **Idea:** Longer draft blocks, so a step can accept more tokens.
- **Observed Result:** Replay estimate about +3% on code only, and optimistic; nothing for chat. Measured: a 16-token suffix-cache round (~85 ms for ~8 accepted tokens) earns less than an 8-token round (~41 ms for ~4.8 tokens).
- **Root Cause:** DFlash2 drafts blocks of 8; longer blocks need a retrained drafter.
- **Rule:** Not worth pursuing without a longer-block drafter.

## 34. Merging the MoE Tail into the Next Layer's Graph (`EXTENSA_LAYER_GRAPH_TAIL=1`)

- **Idea:** Capture each layer's MoE tail (combine) together with the next layer's pre-router work, for one graph launch per layer.
- **Observed Result:** At 16K, GPU idle waiting on the host 0.68 vs 0.22 ms per step, 587 graph instantiations, step 32.1 vs 30.6 ms.
- **Root Cause:** The merged graph reaches the GPU later (GPU idle on the host tripled) and has to be re-instantiated far more often (~97 us per instantiation in a microbenchmark).
- **Rule:** Graph the tail on its own (`EXTENSA_TAIL_GRAPH`, default on); keep the merge opt-in.

## 35. Writing the q8 Packet Straight to Pinned Memory (`EXTENSA_Q8_ZC=1`, `EXTENSA_Q8PKT_FOLD=1`)

- **Idea:** The kernel that makes the int8 activation packet for the CPU experts writes it into mapped pinned host memory, so no D2H copy is needed.
- **Observed Result:** Host time from router-ready to CPU dispatch 1.27 -> 0.42 ms per step, but with layer graphs the step was 2.2% slower at 64K and 2.0% slower at 128K than with the copy. The fold into the HC up/mix kernel: +1.8% at window 6.
- **Root Cause:** The kernel's own writes over PCIe slow it down (the fold: ~5 us more per call) by more than the removed copy saves.
- **Rule:** Kept opt-in, off by default.

## 36. lm_head and Deferred-Commit CUDA Graphs (`EXTENSA_LMHEAD_GRAPH=1`, `EXTENSA_COMMIT_GRAPH=1`)

- **Idea:** Capture the final HC + lm_head (6 launches) and the deferred commit (4 launches) as graphs.
- **Observed Result:** lm_head graph step +0.22% (se 0.21), commit graph +0.29% (se 0.22).
- **Root Cause:** Few launches, a bandwidth-bound lm_head, and a commit that already overlaps the draft: there is no launch cost left to remove.
- **Rule:** Kept opt-in, off by default.

## 37. Expert Skipping as a Default (`EXTENSA_MOE_SKIP`)

- **Idea:** Drop low-weight routed experts that would run on the CPU (`light`: a token's 8th-ranked expert; `fast`: routed weight < 0.09).
- **Observed Result:** Against the exact (deterministic) reference at 16K: light KL 0.017, top-1 97.1%, PPL +1.3%; fast KL 0.016, top-1 97.3%, PPL +0.6%. Write +1-10%, beyond noise only at 250K / max (+5-10%).
- **Root Cause:** CPU experts run in parallel with the GPU hits, so each adds only 17-44 us to the critical path; dropping 15-25% of them saves 1-3 ms of a 40-60 ms step.
- **Rule:** Lossy for a small gain: keep it opt-in.

## 38. Router Lookahead for Expert Copies (sm_61 check of #2)

- **Idea:** Predict layer L+1's experts by running its router on layer L's MoE input, and copy the predicted CPU misses into VRAM ahead of time.
- **Observed Result:** Offline on 128K and max traces: CPU-miss recall / precision 0.54 / 0.40 (128K) and 0.56 / 0.47 (max), against 0.31 / 0.31 for last round's misses. Estimated net -8 to +2 ms per step at max. Not built.
- **Root Cause:** As in #2: each copy reads the same RAM the CPU expert would and competes with the CPU experts for it (67 us per extra copy in flight); at precision <= 0.5 the wasted copies cost more than the hits save.
- **Rule:** As #2.

### Not tried on sm_61

- **Large pages for the expert arena:** untested. Windows needs SeLockMemoryPrivilege ("Lock pages in memory") to allocate large pages, and the arena is registered with `cudaHostRegister`. Soft page faults are already 1-2 per step.

---

## Logging Future Dead Ends

When a candidate optimization fails its kill line under `tools/bench_ab.py`, append a numbered section above with:
1. **Idea** (what was tried + commit/branch)
2. **Observed Result** (paired `B - A` median, min/max, and A/A noise floor)
3. **Root Cause** (hardware/memory/occupancy reason)
4. **Rule** (actionable guardrail for future sessions)
