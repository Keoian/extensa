# extensa on Windows with a Pascal GPU (GTX 1070 / 1080 / 1080 Ti)

This branch (`local-1070`) runs extensa v0.7.3 with Qwen4-35B-A3B NVFP4 and the DFlash2 drafter on Windows
with a Pascal GPU. Every change below was measured on a reference system: GTX 1070 8 GB (sm_61, no tensor
cores), Core i5-12400 and 32 GB of RAM under Windows 11. The GTX 1080 and 1080 Ti (also sm_61) use the same
binary but have not been tested yet. Performance tables for all three cards are in the top-level README.

## Quick start for a new machine

### Requirements

- Windows 10 or 11, 64-bit.
- NVIDIA GPU with compute capability 6.1 and 8 GB or more: GTX 1070, 1080, 1080 Ti. The build below makes sm_61
  code only; another card needs its own `--cuda-arch` (for example 75, 86 or 89).
- NVIDIA driver 576.57 or newer. That is the driver CUDA 12.9 Update 1 ships with. 528.33 is the floor below which
  no CUDA 12 program starts (CUDA 12.9.1 release notes, tables 2 and 3).
- 32 GB RAM. The 16.9 GiB of experts stay in RAM; Windows has no disk-backed fallback.
- A CPU with AVX2: Intel Core 4th gen or newer, any AMD Ryzen.
- About 50 GB free on an SSD. The model is 44 GB, and the 19.1 GiB embedding table inside it is read from disk
  for every token.

### Tools (install once, in this order)

1. Visual Studio 2022 (Community or Build Tools) with the "Desktop development with C++" workload. Do not use
   VS 2026 (version 18): its compiler crashes CUDA's `cudafe++`.
2. CUDA Toolkit 12.9 Update 1 (12.9.1). The installer sets `CUDA_PATH`.
3. Python 3 from python.org (tick "Add python.exe to PATH"), then `pip install -U huggingface_hub ninja`. This
   gives `hf` and `ninja`.
4. Git.
5. vcpkg with PCRE2:
   ```
   git clone https://github.com/microsoft/vcpkg C:\vcpkg
   C:\vcpkg\bootstrap-vcpkg.bat
   C:\vcpkg\vcpkg install pcre2:x64-windows-static
   ```

### Build

In the "x64 Native Tools Command Prompt for VS 2022":

```
git clone -b local-1070 <URL of this repository> extensa
cd extensa
python configure.py --models=qwen4_moe --cuda-arch=61 --cuda-path "%CUDA_PATH%" --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
```

This produces `build\extensa.exe`.

### Download the model

From the `extensa` folder:

```
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models\qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models\qwen4-35b-a3b-dflash2
```

| Folder | Size | What the engine reads |
|---|---|---|
| `models\qwen4-35b-a3b-nvfp4` | 43.7 GiB | `config.json`, `tokenizer_config.json`, `tiktoken.model`, the 11 `model-000NN-of-00011.safetensors` files (the 19.1 GiB PLE table is 128 tensors inside shards 1-5), `preprocessor_config.json` for images |
| `models\qwen4-35b-a3b-dflash2` | 0.74 GiB | `config.json`, `model.safetensors` (the DFlash2 drafter) |

Run a command again to resume an interrupted download. `.gitignore` excludes `models\`, so the downloads do not
show up in `git status`. The launcher also finds the model in two other places: the folders named by
`EXTENSA_MODEL_DIR` and `EXTENSA_DRAFTER_DIR`, and the Hugging Face cache (a plain `hf download RadixArk/...`
without `--local-dir`; set `HF_HOME` first to put that cache on another drive).

### Start

```
tools\windows-chat\start-chat-auto.cmd
```

You can also double-click the file. It first runs a preflight that prints PASS, WARN or FAIL for each check: RAM,
AVX2, GPU and compute capability, driver, CUDA DLLs, model files, free disk and Python. If any check fails, it
stops and says why. Otherwise the engine runs on 127.0.0.1:8087 in the launcher window (close the window or press
Ctrl+C to stop it), the chat page is served on 127.0.0.1:8088 and opens in the browser. The page server
(`tools\windows-chat\chat_launcher.py`) sends `web\index.html` and nothing else, and it stops when the engine
stops. If port 8088 is taken by another program, the launcher says so and does not start. The engine takes about a
minute to load. No flags are needed. Optional settings are listed at the top of the `.cmd`: `IDLE` (seconds idle
before the engine frees VRAM and pinned RAM), `EXTENSA_ARGS` (extra engine flags), `EXTENSA_PORT` and `CHAT_PORT`
(the two ports), `EXTENSA_NO_BROWSER=1` and the model folder variables.

### Package for a PC without the CUDA Toolkit

In the VS 2022 x64 prompt, after `ninja`, run `tools\windows-chat\make-package.cmd`. It builds
`build\package\extensa-windows.zip` (about 560 MB), which contains `extensa.exe`, the CUDA DLLs it imports, the
launcher (`start-chat-auto.cmd`, `preflight.ps1`, `chat_launcher.py`), the chat page (`web\index.html`) and a
README. `BUILD-INFO.txt` records `git describe --always --dirty`, so a package built from uncommitted changes says
`-dirty`. `dumpbin /dependents build\extensa.exe` lists `cudart64_12.dll`,
`cublas64_12.dll`, `cublasLt64_12.dll`, `WS2_32.dll` and `KERNEL32.dll`. The C runtime is linked statically, so
only the three CUDA DLLs (770 MB, mostly cuBLASLt) come from `%CUDA_PATH%\bin`. The PC that runs the package
still needs the NVIDIA driver, Python 3 and the model.

## What changed against v0.7.3

| Change | Files | Measured effect on the GTX 1070 |
|---|---|---|
| Windows build fixes (64 MiB stack, CUDA-13 conditional-graph guard) | `configure.py`, `src/core/memory.cu` | Builds and runs on Windows/MSVC |
| Clear the CUDA error a refused pinned allocation leaves behind | `src/core/memory.cu` | Prompts over 4K tokens no longer fail with HTTP 500 "replicate_embed launch: out of memory" |
| Dynamic pinning: unpin expert slabs when KV pages need pinned RAM, re-pin when they are released (`EXTENSA_DYNAMIC_PIN=0` restores the old behaviour) | `memory.cu/.hpp`, `engine_init.cpp`, `engine_prefill.cpp` | Windows caps pinned GPU-visible RAM at half of system RAM; contexts past ~64K used to fail. Now 64K / 128K / 250K prompts work |
| VRAM KV pages may take 60% of the expert slots (was 10%) | `engine_init.cpp` | 128K prompt: read 248 -> 340 tok/s, write 30 -> 34. 250K: read 187 -> 269. No cost at 1K / 16K |
| Images capped at 1920x1080 by default (`EXTENSA_IMAGE_MAX_PIXELS`) | `engine_prefill.cpp` | A 4K image no longer runs out of VRAM |
| sm_61 MoE prefill kernels: shift/mask loads instead of runtime division; 32 tokens per block in the down projection for prefill | `src/ops/gemv_sm61.cu` | Prompt reading +5-6% (16K: 401 -> 425 tok/s), bit-identical output |
| sm_61 MoE decode: down projection templated for 2 tokens per block (was 8) | `src/ops/gemv_sm61.cu` | Kernel 4-17% faster at real decode shapes, bit-identical; end-to-end gain is within decode noise |
| `EXTENSA_CPU_CHECK=1` / `=2`: compare every CPU-computed expert with the GPU kernel (diagnostic, off by default) | `engine_decode.cpp`, `engine.hpp`, `engine_init.cpp` | CPU and GPU expert results differ by ~0.8% relative L2 |
| Zero-config start: `serve` without `--ctx` uses `--ctx auto` (the largest context whose int8 KV fits in VRAM under the borrow rule; `generate` accepts it too). `--kv-mode auto` keeps int8 and falls back to int4, with a warning, only when an explicit `--ctx` does not fit. One-command Windows launcher with preflight checks and a package script | `main.cpp`, `auto_config.hpp`, `engine.hpp`, `engine_init.cpp`, `tools/windows-chat/` | A start with no flags picks 263,168 tokens with int8 KV (264,192 after the upstream merge). Before, `--ctx` >= 32K on a card with <= 10 GiB silently got int4 KV, which is lossy (KL 0.10-0.135 against int8). dump-logits output bit-identical to the build before |
| FP16 rounding fix in the CPU expert path: the scalar float-to-FP16 conversion ORed the rounding carry into the exponent, so such values were halved (1.9999 -> 1.0). MSVC builds always used it; now the carry is added, and MSVC uses F16C as the rest of the file does (no switch) | `src/ops/cpu_nvfp4.cpp` | About 1 in 4096 FP16 CPU-expert decode outputs were wrong on Windows builds. Found by upstream's q8_f16 parity test; no measurable speed effect |
| Isotonic acceptance tables pick the DFlash2 verify window (`EXTENSA_SPEC_ISO`: default on for greedy rounds only, `1` = all rounds, `0` = old rule), fitted on 13.7K traced full-window rounds and priced with an online linear step-time fit. Diagnostic `EXTENSA_SPEC_TRACE=<file>`: one CSV row per verify round (`EXTENSA_SPEC_TRACE_FULLV=1` verifies the whole block) | `spec_iso.cpp/.hpp`, `spec_iso_tables.inc`, `dflash2.cpp/.hpp`, `engine_decode.cpp`, `ops_hc_ple.cu`, `tools/spec_iso/` | A/B/B/A, greedy write +3.5% geomean at 1K/16K (+1.1 to +7.0% per cell), +1.6% at 64K. Sampled +1.3% (T 0.7) / +0.6% (T 1.0) at 1K/16K but -7% at 64K, so the sampled rule stays opt-in; it is exact (200K-draw TVD test). Greedy output is the argmax whatever the window. Greedy rounds later moved to the acceptance predictor (row below) |
| Opt-in `EXTENSA_SPEC_COST_LINEAR=1`: the default verify-window rule prices windows with the linear step-time fit instead of the concave model | `dflash2.cpp/.hpp` | Off by default. A/B/B/A neutral within the ~5% per-cell noise: geomean +1.1% (T 0.7) and +0.3% (T 1.0) at 1K/16K, -2.9% at 64K T 0.7 |
| Exact verify window for sampled rounds (`EXTENSA_SPEC_DEFX`, default on; `0` restores the old rule): a draft slot's window decision no longer reads that slot's drawn token; per-request online calibration, linear step time, minimum window 2 | `dflash2.cpp/.hpp`, `engine_decode.cpp` | Sampled write, adjusted for content: chat +5.6% (se 0.9), code +2.3% (se 1.0); raw tok/s up in all 10 sampled cells (+0.6 to +8.1%); 96 requests per kind, T 0.7 / 1.0, 1K-64K. Removes the old rule's bias of the output distribution (200K-draw TVD 0.0048; non-causal control 0.087) |
| sm_61 Q6 batch GEMV, lm_head argmax/top-k and HC down compute 4 rows per warp and load each activation once (`EXTENSA_Q6_ROWS4=0` restores the old kernels) | `gemv_sm61.cu` | Removes a ~2.5 ms step jump between verify windows 4 and 5. Verify step -7 to -8% at 1K / 16K / 64K; live write +8.6% (paired geomean, 48 pairs); prompt reading unchanged. Bit-identical |
| sm_61 verify kernels: HC up-mix with compile-time batch and no shared-memory bank conflict (`EXTENSA_HC_UPMIX_B=0`), grouped MoE gate_up/down for <= 8 tokens load their weights before staging activations (`EXTENSA_MOE_PF=0`), the quantize kernel zeroes the expert output instead of a memset (`EXTENSA_MOE_ZERO_FUSE=0`) | `gemv_sm61.cu` | Fixed-window verify -13 to -18% (W2 31.5 -> 27.5 ms, W8 59.0 -> 48.1); live step -12.7 / -11.7 / -9.8% at 1K / 16K / 64K, write +11.8% (paired geomean, 48 pairs). Bit-identical per operand; only the float atomicAdd order of tokens with several experts differs, as it already did between runs |
| sm_61 verify: shared-expert kernels for 2-8 tokens prefetch the next tile and share x across rows (`EXTENSA_SHX=0`; one-token decode keeps the old kernels), GDN qkv+z and QSA q/k/v/indexer projections quantize once and run in one launch (`EXTENSA_Q6_MULTI=0`), small Q6 GEMVs such as the MoE router use one row per warp (`EXTENSA_Q6_SMALL_R1=0`) | `gemv_sm61.cu`, `gemv_q6.cu`, `gemv_common.cuh` | Kernels 4-35% faster at 2-8 tokens (shared expert at 8 tokens 87 -> 66 us); live step -1.3 / -1.3 / -2.2% at 1K / 16K / 64K (se 0.3-0.5); write within acceptance noise (paired geomean 0.993, 48 pairs). Bit-identical |
| sm_61 grouped MoE down kernel for verify reduces a warp's 8 row sums together by recursive halving (`EXTENSA_MOE_DN_HALVE=0`) | `gemv_sm61.cu` | Down kernel 34 / 75 / 122 -> 27 / 57 / 89 us at 1 / 4 / 8 tokens (cold bench); live step -2.0 / -1.5 / -2.8% at 1K / 16K / 64K; write +1.1% (paired geomean, 48 pairs). Bit-identical |
| CPU expert pool: workers join each decode/verify call before they take work and claim the static row ranges, so a worker the OS deschedules no longer stalls the others (`EXTENSA_CPU_POOL_ROBUST=0` restores the old dispatch). Diagnostics: `EXTENSA_SPLIT_TRACE=<file>` (CPU/GPU expert split per verify layer), `EXTENSA_POOL_TRACE=1` | `cpu_nvfp4.cpp/.hpp`, `engine_decode.cpp`, `engine_cache.cpp` | The stalled barrier cost 1.6-2.5 ms per round in most runs. Live step -1.6 / -0.2 / -1.3% at 1K / 16K / 64K, +0.1% at 128K; write +2.5% (paired geomean, 48 pairs). Bit-identical |
| sm_61 long-context prefill: recursive-halving epilogues in the prefill grouped MoE kernels, for calls of 64 tokens or more (`EXTENSA_MOE_PF_HALVE=0`); the FP8 indexer scorer runs the emulated MMA's exact FP32 chain directly (`EXTENSA_QSA_IDX_SM61=0`); score-first 4-head QSA window attention (`EXTENSA_QSA_ATT_SF=0`). `EXTENSA_QSA_SUBPROFILE=1` now also times the sm_61 FP32 QSA path | `gemv_sm61.cu`, `ops_qsa.cu`, `engine_prefill.cpp` | Prompt reading 16K 429 -> 526 tok/s (+23%), 64K 398 -> 528 (+33%), 128K 358 -> 513 (+43%; time to first token 358 -> 250 s). Verify step unchanged or faster. Each kernel bit-identical to the old one on the same inputs |
| PLE row reads: batches of >= 512 reads go over 4 reader threads, each keeping 64 reads in flight (`EXTENSA_IO_LANES=0` restores one thread with 128-read barriers) | `src/core/io_uring_store.cpp/.hpp` | 16K chunk PLE fetch 2.0-2.6 s -> 1.45-1.7 s (8-9 s -> under 3 s when the SSD is slow) |
| Chunked prefill fetches the next chunk's PLE rows while the current chunk runs (`EXTENSA_PLE_PREFETCH_NEXT=0` turns it off) | `engine_prefill.cpp`, `engine.hpp`, `engine_init.cpp` | Prompt reading, with the row above: 16K 516 -> 538, 64K 458 -> 537, 128K 503 -> 534 tok/s; output unchanged |
| Model load reads the shards with unbuffered 4 MiB reads instead of copying from a file mapping (`EXTENSA_LOAD_DIRECT=0` or `--buffered-ple` restores the mapping) | `weights.cpp` | Expert load median 44 -> 24 s; no 17 GiB of file cache that pushes other programs to the page file |
| Fewer small copies on the copy engine: per-layer router and CPU-result copies, verify embedding/PLE upload and the accept readback go through a copy kernel on mapped pinned memory (`EXTENSA_ZC_SMALL=0` turns it off); the verify anchor's PLE rows are read while the drafter runs (`EXTENSA_PLE_ANCHOR_PREFETCH=0`), and `EXTENSA_PLE_EARLY_SUBMIT` defaults to 1 on Windows; the linear step-time prior takes its level from observed rounds (`EXTENSA_SPEC_LIN_PRIOR_SCALE=0`). Diagnostic `EXTENSA_ROUND_TRACE=<file>` (GPU and host timeline per round) | `engine_decode.cpp`, `engine_cache.cpp`, `engine_init.cpp`, `dflash2.cpp/.hpp`, `dflash2_ops.cu`, `memory.cu/.hpp` | Under WDDM each small in-stream copy costs 15-17 us (~1.8 ms per round at 1K); layer-0 PLE stall 1156 -> 76 us. Live step -8.0 / -7.9 / -7.6% at 1K / 16K / 64K, -7.9% at 128K; write +7.0% (paired geomean, 48 pairs). Copies byte-exact. Without the prior scaling one T 0.7 session stayed at window 2 |
| sm_61 verify window indexer scorer without the emulated MMA (`EXTENSA_QSA_IDX_WIN_SM61=0`; `EXTENSA_QSA_IDX_WIN_CHECK=1` runs both and compares), HC down 2 rows per block (`EXTENSA_HC_DOWN_RPB2=0`). Diagnostic `EXTENSA_ROUND_TRACE_K=1` (marks after each pre-MoE kernel group) | `ops_qsa.cu`, `gemv_sm61.cu`, `engine_decode.cpp` | Indexer selection 290 -> 176 us per call at 64K, 471 -> 261 at 128K. Live step at equal window -1.5 / -1.9 / -2.6% at 1K / 16K / 64K, 128K round -5.9%; write +4.0% (paired geomean, 48 pairs); prompt reading unchanged. Bit-identical (0 differing words) |
| sm_61 verify: window attention taking 2 cells per step (`EXTENSA_QSA_ATT_S2X=0`), window indexer scorer compiled for the window's query count (`EXTENSA_QSA_IDX_WIN_NQ=0`), MLP-path block inject inside the HC down kernel (`EXTENSA_HC_MLP_INJ_DOWN=0`), the router top-8 kernel writes its result straight to mapped memory (`EXTENSA_ROUTER_MIRROR=0`) | `ops_qsa.cu`, `gemv_sm61.cu`, `gemv_q6.cu`, `gemv_common.cuh`, `gemv.hpp`, `dflash2_ops.cu`, `engine_decode.cpp` | 64K attention W3 126 -> 87 us, W6 248 -> 169; 64K scorer 117-128 -> 66-111 us. Live step -1.3 / -1.8 / -4.2% at 1K / 16K / 64K, 128K round -3.7%; write +1.3% (paired geomean, 48 pairs); prompt reading unchanged. Bit-identical (0 differing words) |
| sm_61 drafter: NVFP4 batch GEMV with 1, 2 or 4 rows per warp (`EXTENSA_NVFP4_ROWS=0`), up to 6 NVFP4 matrices on one input in one launch (`EXTENSA_NVFP4_MULTI=0`), per-round draft inputs and outputs through copy kernels on mapped memory (`EXTENSA_DF2_ZC=0`), sliding-window attention taking 2 keys per step (`EXTENSA_DF2_SWA_G=0`), Q6 rows kernels (lm_head, projections) reduce by recursive halving (`EXTENSA_Q6_HALVE=0`). Diagnostic `EXTENSA_ROUND_TRACE_K=2` (marks inside the draft graph) | `gemv_sm61.cu`, `gemv_moe_nvfp4.cu`, `gemv.hpp`, `gemv_common.cuh`, `dflash2.cpp/.hpp`, `dflash2_ops.cu`, `engine_decode.cpp` | Drafter 4.28 -> 2.94 ms per round at 1K. Live step -5.4 / -5.2 / -5.2% at 1K / 16K / 64K, 128K round -1.8% (se 1.5); write +5.8% (paired geomean, 48 pairs). Bit-identical (0 differing words) |
| Opt-in `EXTENSA_LOCK_TAIL=1`: VirtualLock the pageable part of the expert arena (the ~2.1 GiB that is not pinned) after raising the minimum working set; skipped above `EXTENSA_LOCK_TAIL_MAX_MIB` (4096). Diagnostics: `EXTENSA_TAIL_TRACE=<file>` (tail residency), `EXTENSA_WS_WATCH=1` (faults by address), eviction / tail / page-fault fields in `EXTENSA_ROUND_TRACE` | `memory.cu/.hpp`, `weights.cpp`, `engine_decode.cpp`, `engine_cache.cpp` | Off by default. While at least ~1 GiB of RAM is available Windows does not trim the tail (0 faults). With the working set emptied every 3 s, decode steps are 17% slower unlocked and 8% slower locked |
| Small exact decode items: drafter top-k selected by rank (`EXTENSA_DF2_TOPK_RANK=0` turns it off), drafter activation quantize fused into the kernels that produce it (`EXTENSA_DF2_Q8_FUSE=0`), verify router GEMV, top-8 and route plan in one launch (`EXTENSA_ROUTER_FUSE=0`), post-residual norm writes the int8 input of the HC down GEMV (`EXTENSA_HC_Q8_FUSE=0`), per-step env reads cached (`EXTENSA_ENV_PER_ROUND=1` reads them every step again) | `dflash2_ops.cu`, `dflash2_topk_rank.cuh`, `dflash2.cpp`, `q8_per32.cuh`, `gemv_sm61.cu`, `ops_hc_ple.cu`, `engine_decode.cpp`, `env_once.hpp` | Drafter 90-110 us less per step; verify before the MoE 170 us less per step at window 3; 128K generate step -4.0% (56.0 -> 59.0 tok/s). Live write within noise. Shadow compare of every replaced kernel: 0 differing words |
| Shorter host gap between draft and verify: hot-path env flags read once (`EXTENSA_ENV_CACHE_ALL=0` turns it off), the token-independent verify prologue runs while the GPU drafts (`EXTENSA_PRE_VERIFY_HOOK=0`), verify embeddings read straight from mapped pinned memory (`EXTENSA_EMB_DIRECT=0`), GDN norm-gate writes the int8 input of the next GEMV (`EXTENSA_GDN_Q8_FUSE=0`) | `env_once.hpp`, `main.cpp`, `dflash2.cpp`, `engine_decode.cpp`, `ops_gdn.cu`, and the kernels that read env flags | GPU idle between draft and layer 0: 146 -> 68 us. Live step -0.8 / -1.2 / -1.7% at 1K / 16K / 64K, write +3.1% (84 pairs; +2.3% without the slow first pair). Shadow compare: 0 differing words |
| Asynchronous verify CPU experts: the GPU copy of the CPU results waits on a flag in mapped memory, so the host queues the combine and the next layer while the CPU works (`EXTENSA_CPU_ASYNC=0` turns it off) | `cpu_nvfp4.cpp/.hpp`, `engine_decode.cpp`, `engine_init.cpp`, `dflash2_ops.cu`, `memory.cu/.hpp` | Fixed-window 16K step -3.7%. Together with the fused combine below: live step -3.4 / -4.0 / -3.5% at 16K / 64K / 128K, write +4.3% (28 pairs); 250K / max write +5.0% / +4.7% (6 pairs each). Async and sync results byte-identical in the unit test |
| Fused MoE combine now runs: since an upstream struct change, an aggregate initializer put `defer_combine` into the wrong field, so the fused kernel never ran (`EXTENSA_FUSED_COMBINE=0` turns it off) | `engine_decode.cpp`, `tests/test_qwen4_phases.cpp` | MoE tail 10.44 -> 7.85 us per layer (~0.1 ms per step). Byte-identical to the two-launch form (unit memcmp, 13 cases; shadow compare 379M words, 0 differ) |
| The drafter's prompt index (Shadow-View SAM) is built on a worker thread during prompt reading instead of in the first decode step (`EXTENSA_SHADOW_PRESYNC=0` turns it off). Opt-in `EXTENSA_LRFU_FAST_DECAY=1`: faster expert-cache score decay while fewer than `EXTENSA_LRFU_FAST_DECAY_SLOTS` (2600) slots are active. Diagnostics: `EXTENSA_PROMO_BASE`, `EXTENSA_RESIDENCY_DUMP` | `engine_prefill.cpp`, `engine_decode.cpp`, `engine_init.cpp`, `engine.hpp` | First-step stall 354 -> 0.1 ms at 128K and 778 -> 0.1 ms at max; first 100 tokens 1.89 -> 1.41 s (128K) and 2.45 -> 1.46 s (max); prefill unchanged. Changes drafting only. Fast decay raises the hit rate 2-4 points at 250K / max but makes 1.7x the promotions; live steps there were 2.4-3.3% slower, so it stays off |
| Layer-gated promotion copies: the round-end flush issues the first 16 expert copies into VRAM, the rest follow after each verify layer's MoE combine (`EXTENSA_PROMO_GATE=0` turns it off; default 2 per layer), only from 96K context (`EXTENSA_PROMO_GATE_MIN_CTX`, 98304; 0 = every length). Diagnostics: `EXTENSA_PROMO_DUMMY`, `EXTENSA_LOOKAHEAD_TRACE` | `engine_cache.cpp`, `engine_decode.cpp`, `engine_init.cpp`, `engine_prefill.cpp`, `engine.hpp` | 128K: the first 12 steps after the prompt 65.0 -> 56.4 ms (-13%); steady steps within noise. Below 96K the old code path runs (the gate was 1% slower at 64K). Same promotions, only their timing changes |
| Opt-in, measured not faster: own streams for the CPU-expert activation copy (`EXTENSA_Q8_STREAM=1`) and for promotion copies (`EXTENSA_PROMO_STREAM=1`); the HC up/mix kernel writes the int8 activation packet into mapped host memory (`EXTENSA_Q8PKT_FOLD=1`) | `engine_decode.cpp`, `engine_init.cpp`, `engine_cache.cpp`, `engine.hpp`, `gemv_sm61.cu`, `gemv_q6.cu`, `gemv_common.cuh`, `gemv.hpp`, `tests/test_qwen4_phases.cpp` | Off by default. Both streams: live step 0.7-1.9% slower. Packet fold: bit-exact, step -0.5% at window 3 and +1.8% at window 6 |
| Diagnostic `EXTENSA_SPEC_W_CYCLE` (with `EXTENSA_SPEC_W_CYCLE_START`, `EXTENSA_SPEC_W_FULL_START`): forced verify windows in phases, to measure step cost per window and full-window acceptance; round-trace "C" line | `engine_decode.cpp` | Off by default. Showed that a measured or context-aware cost model changes the window choice by -0.1 to +0.6% in replay, so the chooser was left as is |
| Greedy acceptance predictor: a logistic model on the drafter's confidence and per-slot state picks how many drafted tokens to verify (`EXTENSA_SPEC_ACC=0` restores the ISO tables; sampled rounds unchanged). Diagnostic `EXTENSA_SPEC_ACC_AB=1` (on for odd seeds, for A/B in one server) | `spec_iso.cpp/.hpp`, `engine_decode.cpp`, `tests/test_spec_iso.hpp` | Live A/B in one server, adjusted for content: greedy write +1.6% (se 0.5, 328 requests, 1K-264K), +3.4% (se 1.6) at 128K-264K; no context significantly slower. Greedy verification stays exact |
| Opt-in, lossy: skip low-weight CPU-miss experts in verify MoE layers (`EXTENSA_MOE_SKIP=light` drops a token's 8th-ranked expert when it would run on the CPU; `fast` drops CPU misses with routed weight < 0.09). VRAM hits, PCIe-split experts, the shared expert and each token's top-1 expert are never dropped. Adds the `skip-eval` command | `moe_skip.hpp`, `engine_decode.cpp`, `engine_cache.cpp`, `engine_init.cpp`, `engine.hpp`, `dflash2_ops.cu`, `main.cpp`, `tests/test_moe_skip.hpp` | Off by default. Against the exact (deterministic) reference at 16K: light KL 0.017, top-1 97.1%, PPL +1.3%; fast KL 0.016, top-1 97.3%, PPL +0.6%. Write +1-10% per context, beyond noise only at 250K / max (+5-10%) |
| Deterministic expert sums: upstream's sm_61 grouped MoE down kernels added each token's expert outputs with float `atomicAdd`, so the order, and the last bits, changed from run to run. They now add 2^-36 fixed-point int64 partials with integer atomics and flush once per layer (`EXTENSA_MOE_DET=0` restores the old kernels). `fork_restore` also drops stale promotion-ring entries. Diagnostic `EXTENSA_DET_TRACE` | `gemv_sm61.cu`, `gemv.hpp`, `engine_decode.cpp`, `engine_init.cpp`, `engine_cache.cpp`, `engine.hpp`, `main.cpp`, `tests/test_qwen4_kernels.cpp` | Teacher-forced repeats are bitwise identical (KL 0, top-1 100%; before: KL 0.011-0.017, top-1 96.5-98.8%). Verify time unchanged within 1-2%. Live generation still differs run to run (see Known issues). This commit made ptxas spill one kernel instance, which slowed verify windows of 9-16 tokens; fixed by 1c89a31 (last row) |
| Per-layer CUDA graphs in the verify step: each layer's work up to the router wait is captured every round and replayed with `cudaGraphExecUpdate` (`EXTENSA_LAYER_GRAPH=0` turns it off). Opt-in: the MoE tail merged into the next layer's graph (`EXTENSA_LAYER_GRAPH_TAIL=1`), the q8 packet written to mapped memory instead of copied (`EXTENSA_Q8_ZC=1`) | `engine_decode.cpp`, `engine.hpp`, `engine_init.cpp`, `memory.cu/.hpp`, `main.cpp` | Step at equal window -1.1 to -3.3% at 1K-250K; live -2.3 to -3.9%, write +2.2% (se 1.0, 32 pairs). Bit-identical (teacher-forced logit hash, shadow compare, dump-logits unchanged). Both opt-ins measured slower |
| Each layer's MoE tail as one graph (`EXTENSA_TAIL_GRAPH=0` turns it off); layers 0-1 graphed too (`EXTENSA_LAYER_GRAPH_FROM`, default 0, 2 = before), with layer 0's head left eager (`EXTENSA_LAYER_GRAPH_L0_SPLIT=0` captures all of it). Opt-in: lm_head graph (`EXTENSA_LMHEAD_GRAPH=1`), deferred-commit graph (`EXTENSA_COMMIT_GRAPH=1`) | `engine_decode.cpp`, `engine.hpp`, `main.cpp`, `tests/test_qwen4_kernels.cpp`, `tests/test_main.cpp`, `tests/test_common.hpp` | Step -0.1 to -0.7% at equal window; live within noise. Bit-identical (logit hash, shadow compare, new tail memcmp test). The lm_head and commit graphs gave no gain |
| Grouped MoE down kernel: the per-token reduction loop is unrolled to its compile-time maximum, so ptxas keeps the accumulators in registers again (no switch) | `gemv_sm61.cu` | Verify windows of 9-16 tokens (greedy rounds from the suffix cache) 178 -> 93 ms; 1K greedy write +14.7% (se 3.5) over the build before, level with the build before `EXTENSA_MOE_DET`. Old and new kernel bitwise identical (harness, 8 cases) |

## Build (Windows)

See "Quick start" above for the tools. From a VS 2022 x64 command prompt (VS 18 crashes `cudafe++`):

```
python configure.py --models=qwen4_moe --cuda-arch=61 --cuda-path "%CUDA_PATH%" --static --pcre2-dir <vcpkg>\installed\x64-windows-static
ninja
```

`build\extensa.exe` imports `cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll`. To run it, either
keep `%CUDA_PATH%\bin` on PATH (the launcher adds it) or put the three DLLs next to the exe (the package does
that).

## Run

The usual way is `tools\windows-chat\start-chat-auto.cmd`. To run the engine by hand:

```
build\extensa.exe serve <models>\qwen4-35b-a3b-nvfp4 --dflash <models>\qwen4-35b-a3b-dflash2 --host 127.0.0.1 --port 8087
```

- You do not need `--ctx` or `--kv-mode`.
- Context: without `--ctx`, serve uses `--ctx auto`. Once the expert cache is sized, it picks the largest
  context whose int8 KV cache fits in VRAM: spare expert slots plus up to 60% of the expert slots, capped at
  1,048,576 tokens. It prints the numbers at startup. On the 8 GB 1070 this is about 264K tokens; an 11 GB card
  gets more. If `EXTENSA_VRAM_KV_PAGES=N` is set, the auto context and the int8/int4 choice below use N pages as
  the VRAM budget, as the engine does at run time.
- GPUs with about 24 GB or more: the default `--ctx auto` sizes the expert cache as for 1,048,576 tokens, so it
  takes all free VRAM (up to 17,408 slots, 28.7 GiB). At 11,264 slots or more (all 10,240 experts plus 1,024
  spare) the engine releases the 16.9 GiB host expert arena and borrows no expert slots for KV (the existing B3
  rule), so the auto context is (slots - 10,240) / 7 pages of 1,024 tokens. Pass `--ctx N` to size the cache for a
  fixed context instead.
- KV mode: the KV cache is int8 by default. Extensa switches to int4 only when you ask for more
  context (`--ctx N`) than fits in VRAM at int8. int4 is lossy, and extensa prints a warning when it uses it.
- To override, pass `--ctx N` (for example `--ctx 65536`) and/or `--kv-mode int8` or `--kv-mode int4`; an
  explicit `--kv-mode` always wins. With `--kv-mode int8` and a context larger than what fits, the KV cache
  spills to pinned RAM, then to disk, and gets much slower. With the launcher, use
  `set EXTENSA_ARGS=--ctx 65536 --kv-mode int8`.
- RAM: you need 32 GB. The 16.9 GiB expert arena is pinned in RAM (the disk-backed fallback is Linux-only). At
  start the engine pins only what is free minus 2.5 GiB, so close large programs first for full speed.
- "Lock pages in memory" (SeLockMemoryPrivilege) is not needed. On Windows the arena is ordinary memory with
  2 MiB alignment, not large pages (`advise_hugepage` is a no-op there). The NVIDIA driver pins it through
  `cudaHostRegister`.
- CPU: AVX2 is required. The Windows (MSVC) build uses `/arch:AVX2` and the plain AVX2 CPU expert path
  (`__AVXVNNI__` is never defined), so the same binary runs on Intel 12th gen and AMD Zen 2/3 (e.g.
  Ryzen 5 5500). CPU threads and the CPU share of prompt reading are chosen automatically.

## Known issues

- Quality on sm_61: extensa's own KLD gate (dump-logits against `EXTENSA_DENSE_BF16=1`) measures KL 0.099
  against a 0.025 limit (top-1 agreement 92%). About 0.095 of it comes from the 6.25-bit dense weight
  format. The gate saturates: adding just 0.1% random noise to the BF16 dense weights already scores 0.038,
  and an 8-bit dense format scores 0.053, so the gate cannot rank dense formats on this model. The 6.25-bit
  format is kept; only a task benchmark could justify the 2 GB (40% of expert slots) that BF16 dense would cost.
- Output is not bit-reproducible run to run. Since `EXTENSA_MOE_DET` the verify step sums the experts in a
  fixed order, but prefill still sums with float atomics, and which experts run on the GPU and which on the
  CPU (whose results differ in the last bits) depends on timing.
- int4 KV is lossy. The auto-pick uses it only when the `--ctx` you ask for does not fit at int8, and it
  prints a warning when it does. Pass `--kv-mode int8` to keep int8 at any context.
- The launcher and the chat page server are a Python script (`chat_launcher.py`), so Python 3 must be installed.
