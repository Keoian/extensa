# Extensa

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__120a%20%C2%B7%208%20GB%20VRAM-76b900)](configure.py)
[![Stack](https://img.shields.io/badge/C%2B%2B20%20%2B%20CUDA-Zero%20Python%20Runtime-f7a41d)](configure.py)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

## This fork: Windows + GeForce GTX 10-series (Pascal), branch `local-1070`

This branch runs extensa with Qwen4-35B-A3B NVFP4 and the DFlash2 drafter on Windows with a Pascal GPU. It was
built and measured on a reference system with a **GTX 1070 8 GB, Intel Core i5-12400, 32 GB RAM and Windows 11**. The GTX 1080 and 1080 Ti use
the same binary (all three are `sm_61`) but have not been tested; their numbers below are inferred from specs. No
flags are needed: the engine picks the context size and KV cache format for the card it finds. Details, the change
list and known issues are in [`docs/WINDOWS_PASCAL.md`](docs/WINDOWS_PASCAL.md). The rest of this README (after
this section) is upstream's and describes an RTX 5060 laptop.

### Build and run on Windows

**You need:** Windows 10/11 64-bit; a GTX 1070, 1080 or 1080 Ti (compute capability 6.1, 8 GB+); NVIDIA driver
576.57 or newer (528.33 is the hard floor); 32 GB RAM (16.9 GiB of experts stay pinned in RAM); a CPU with AVX2
(Intel 4th gen+, any AMD Ryzen; 6 cores recommended, for example a Core i5-12400 or Ryzen 5 5500); about 50 GB free on an SSD (part of the model is read from disk for every token).

**Install once:**
1. Visual Studio 2022 (Community or Build Tools) with "Desktop development with C++". Not VS 2026 (version 18): its
   compiler crashes CUDA's `cudafe++`.
2. CUDA Toolkit 12.9 Update 1 (12.9.1).
3. Python 3 (tick "Add python.exe to PATH"), then `pip install -U huggingface_hub ninja`.
4. Git.
5. vcpkg with PCRE2:
   ```
   git clone https://github.com/microsoft/vcpkg C:\vcpkg
   C:\vcpkg\bootstrap-vcpkg.bat
   C:\vcpkg\vcpkg install pcre2:x64-windows-static
   ```

**Build** (in the "x64 Native Tools Command Prompt for VS 2022"):
```
git clone -b local-1070 <URL of this repository> extensa
cd extensa
python configure.py --models=qwen4_moe --cuda-arch=61 --cuda-path "%CUDA_PATH%" --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
```

**Download the model** (from the `extensa` folder; 43.7 GiB + 0.74 GiB, rerun to resume):
```
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models\qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models\qwen4-35b-a3b-dflash2
```

**Start:** run or double-click `tools\windows-chat\start-chat-auto.cmd`. A preflight checks RAM, AVX2, GPU,
driver, CUDA DLLs, model files, disk and Python, and stops with an explanation if something is missing. The engine
then loads (about a minute) on `127.0.0.1:8087` (OpenAI-compatible: `/v1/chat/completions`) and a chat page opens
from `127.0.0.1:8088`. Close the launcher window to stop both.

To run the engine by hand:
```
build\extensa.exe serve models\qwen4-35b-a3b-nvfp4 --dflash models\qwen4-35b-a3b-dflash2 --host 127.0.0.1 --port 8087
```
Without `--ctx` it picks the largest context whose int8 KV cache fits in VRAM and
prints it; `--ctx N` and `--kv-mode int8|int4` override. int4 KV is lossy and is only picked automatically (with a
warning) when an explicit `--ctx` does not fit at int8.

**PC without the build tools:** `tools\windows-chat\make-package.cmd` (run in the VS 2022 x64 prompt after
`ninja`) makes `build\package\extensa-windows.zip` (about 560 MB) with the exe, the three CUDA DLLs it needs and
the launcher. The target PC then needs only the NVIDIA driver, Python 3 and the model.

### Performance

Default start with no flags: int8 KV cache, DFlash2 drafter on, one user through the chat server. **Read** =
prompt processing (prefill), **write** = generation (decode), in tokens per second. Time to first token is
roughly prompt length / read speed. "Experts on GPU / on CPU": the model has 10,240 experts (40 layers x 256);
those that fit in VRAM run on the GPU, the rest run on the CPU from system RAM (see the notes below the tables).

#### GTX 1070 8 GB: measured (reference system: Core i5-12400, 32 GB RAM)

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU | Basis |
|---|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **~20 s** (12 s image encoding) | 45.3 | 2,994 (29%) / 71% | measured |
| 1.5K | 362 | ~4 s | 44.6 | 2,994 (29%) / 71% | measured |
| 5.5K | 423 | ~13 s | 41.6 | 2,966 (29%) / 71% | measured |
| 16K | 429 | ~38 s | 40.4 | 2,896 (28%) / 72% | measured |
| 64K | ~400 | ~2.7 min | ~37 | 2,560 (25%) / 75% | estimate: an older build measured 323-334 / 36, plus measured gains since |
| 128K | 356 | ~6 min | 33.1 | 2,126 (21%) / 79% | measured |
| 250K | 269 | ~15.5 min | 31-37 | 1,293 (13%) / 87% | two single runs (36.6 and 31.5), before a 5% read-speed gain |
| **263K (max, picked automatically)** | ~275 | ~16 min | ~30-35 | 1,209 (12%) / 88% | estimate |

#### GTX 1080 8 GB: inferred from specs, not measured (assumes a 6-core AVX2 CPU and 32 GB RAM)

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU |
|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **~15-16 s** (9-10 s image encoding) | 50-54 | ~2,994 (29%) / 71% |
| 1.5K | 450-490 | ~3.3 s | 49-54 | ~2,994 (29%) / 71% |
| 5.5K | 530-570 | ~10 s | 46-50 | ~2,966 (29%) / 71% |
| 16K | 535-580 | ~29 s | 44-48 | ~2,896 (28%) / 72% |
| 64K | 500-540 | ~2.1 min | 41-44 | ~2,560 (25%) / 75% |
| 128K | 445-480 | ~4.6 min | 36-40 | ~2,126 (21%) / 79% |
| 250K | 350-380 | ~11.5 min | 34-42 | ~1,293 (13%) / 87% |
| **~263K (max, est.)** | 345-370 | ~12.3 min | 33-41 | ~1,209 (12%) / 88% |

#### GTX 1080 Ti 11 GB: inferred from specs, not measured (assumes a 6-core AVX2 CPU and 32 GB RAM)

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU |
|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **~12-14 s** (7-8 s image encoding) | 58-68 | ~4,814 (47%) / 53% |
| 1.5K | 540-620 | ~3 s | 58-67 | ~4,814 (47%) / 53% |
| 5.5K | 630-720 | ~8 s | 54-62 | ~4,786 (47%) / 53% |
| 16K | 640-730 | ~24 s | 53-61 | ~4,716 (46%) / 54% |
| 64K | 600-680 | ~1.7 min | 48-56 | ~4,380 (43%) / 57% |
| 128K | 530-600 | ~3.7 min | 43-50 | ~3,946 (39%) / 61% |
| 250K | 400-460 | ~9.5 min | 40-50 | ~3,113 (30%) / 70% |
| 384K | 340-390 | ~18 min | 36-45 | ~2,140 (21%) / 79% |
| **~420K (max, est.)** | 330-375 | ~20 min | 35-44 | ~1,937 (19%) / 81% |

**How the other two cards were inferred** (all three are PCIe 3.0 x16):

| | GTX 1070 | GTX 1080 | GTX 1080 Ti |
|---|---|---|---|
| FP32 compute (int8 dp4a is 4x) | 6.5 TFLOPS | 8.9 TFLOPS (1.37x) | 11.3 TFLOPS (1.75x) |
| Memory bandwidth | 256 GB/s | 320 GB/s (1.25x) | 484 GB/s (1.89x) |
| VRAM / expert slots | 8 GB / 3,008 (measured) | 8 GB / ~3,008 | 11 GB / ~4,830 |
| Max context (int8 KV in VRAM) | 263K (measured) | ~263K | ~420K |
| Read and image-encoding factor | 1x | 1.25-1.35x | 1.5-1.7x |
| Write factor | 1x | 1.1-1.2x | 1.3-1.5x |

- Read and image encoding are compute-bound on the 1070 (GPU 90-100% busy), so they scale with compute, minus
  fixed costs such as the disk reads of the embedding table.
- About 17% of each write step is CPU and driver overhead that does not get faster with the GPU; the rest is
  memory-bandwidth-bound GPU work.
- The engine prints the real slot count and context at startup. Expect less if the card also drives large or
  multiple monitors. Factory clocks vary by card model (about +/-10%). Rows above 263K are the least certain.

**CPU.** The CPU runs the experts that are not in VRAM and part of prompt processing, so it affects write speed
more than read speed. Any AVX2 CPU works; 6 cores and dual-channel RAM are a good baseline. Reference examples:

| CPU | Cores / threads | Role in these tables |
|---|---|---|
| Intel Core i5-12400 | 6 / 12, AVX2 + AVX-VNNI | measured system (GTX 1070) |
| AMD Ryzen 5 5500 (Zen 3) | 6 / 12, AVX2 | assumed for the GTX 1080 Ti estimate (slightly slower per core, so its write factor is set a little lower) |

The Windows build uses the plain AVX2 expert path on every CPU (AVX-VNNI is not used), so both run the same
binary. A CPU with fewer or slower cores mainly lowers write speed at long context, where more experts run on the
CPU.

**Experts on GPU vs CPU.** The VRAM expert cache starts at 3,008 slots on an 8 GB card (~4,830 on the 1080 Ti).
Context evicts experts from the GPU: every 1,024 tokens of int8 KV cache takes 7 expert slots, up to 60% of the
slots, which is what sets the max context. Experts that are not on the GPU run on the CPU from RAM. The
percentages count experts, not work: the engine keeps the most-used experts on the GPU and swaps hot ones back in,
so the GPU does a larger share of the expert work than its share of experts. The 1080 Ti keeps more experts on
the GPU at 250K than an 8 GB card has with an empty context, so it may hold its write speed better at long
context than its table assumes.

**Images are reduced to 1080p.** Any image larger than 1920x1080 (2,073,600 pixels) is scaled down to that size,
keeping its aspect ratio; a 4K screenshot becomes 1920x1080. On the 8 GB 1070 a 4K image ran out of VRAM, and the
cap keeps image time near 20 s. Small text survives: a 1080p screenshot of a system monitor was read correctly.
Set `EXTENSA_IMAGE_MAX_PIXELS=<pixels>` before starting to change the cap (`0` = only the model's own limit). An
image deep into a long conversation is not measured; image encoding borrows expert slots for its workspace.

**Run to run:** write speed varies about +/-15% between identical runs (how many drafted tokens are accepted), and
output is not bit-reproducible. Predictable text such as code usually writes faster (not measured here).

---

### Run a 35B frontier model (36 GB of weights) at 161 tok/s average interactive chat (202–220 tok/s coding) and 5,200–5,659 tok/s cold prefill on an 8 GB laptop GPU, with up to 1M native context.

[`Qwen4-35B-A3B`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) is over **4× larger** than the 8 GB of VRAM on a laptop RTX 5060: 16.9 GiB of MoE experts (even in NVFP4) plus a 19.1 GiB embedding table. Most inference engines either refuse to load it or crawl at around 10 tok/s while waiting on the CPU.

**Extensa** is a C++20 and CUDA inference engine built from scratch for everyday 8 GB+ consumer GPUs (from Pascal GTX 10-series `sm_61` through Blackwell RTX 50-series `sm_120a`), with no Python runtime and no weight conversion. Named after Descartes' *res extensa*, it coordinates your GPU, system RAM, CPU cores, and NVMe SSD as a single pipeline to run raw Hugging Face safetensors at interactive speed, complete with an OpenAI + Anthropic-compatible server, tool calling, structured JSON output, persistent NVMe prefix caching, zero-flag hardware auto-config, and automatic idle sleep.

| **161 tok/s chat · 220 coding** | **5,200–5,659 tok/s prefill** | **1M native context · 0 MiB idle** | **0.0159–0.0226 KLD** |
| :---: | :---: | :---: | :---: |
| Balanced 6-prompt `T=0.7` mean (**`+18.9%`** vs `v0.7.2`; **`202–220`** `T=0.7` code · **`329`** 2-turn edits) | 8.4K cold prompt in **`1.49–1.60s`** (`-30 ms` ABBA in `v0.7.3`; **236.5K tok/s** 470K NVMe restore) | Elastic INT4/INT8 KV + NVMe spill (**`3,247` VRAM slots · 0 lost @ 1M**) · v3 lazy KV cache & `0 MiB` idle | `0.0226` ALL / `0.0159` sparse tail vs `BF16+INT8` gold (`99.9%` top-5), 0 warnings `sm_75`+`sm_120a` |

![extensa v0.7.3 Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.gif)

---

## Built for Real Daily Use

Most high-speed LLM engines assume a 24–128 GB datacenter card. Extensa is engineered to live smoothly on the laptop or desktop you actually work on every day:

- **Zero Python runtime, zero repacking:** Builds with `ninja` into a single native C++20/CUDA binary (`build/extensa`) that reads raw Hugging Face `safetensors` shards directly on startup (with an optional `--portable` x86_64 AVX2 build and zero SDK build dependencies for opt-in Vulkan iGPU or Intel NPU Vision offload via runtime `dlopen`).
- **12–16× faster than `llama.cpp` on the same 8 GB GPU:** Delivers **160.7 tok/s** balanced 6-prompt interactive `T=0.7` chat (`+18.9%` vs `v0.7.2`; **202–220 tok/s** `T=0.7` coding, **240 tok/s** greedy JSON, **`329 tok/s`** 2-turn coding edits, **154–163 tok/s** at 8.4K `T=0.7`, and **155.9 tok/s** at 470K NIAH) with up to **1M native context** and **0% everyday regression** on an 8 GB RTX 5060 Laptop — **12–16× faster** than full-quality `llama.cpp` (`10–15 tok/s`), **3.4× faster** than 2-bit `UD-IQ2_XXS` (`44–51 tok/s`), and **173–189× faster** on cold 8.4K prompt prefill (**`5,200–5,659 tok/s`** in **`1.49–1.60s`** vs `~30 tok/s`). Its `cpu_nvfp4` V2 engine (`80 GB/s` on 14T) + WaitPkg low-power waits (`UMONITOR`/`UMWAIT C0.1` + `TPAUSE C0.2`) eliminates CPU busy-spin waste while *improving* decode speed (`+4.4%`). Auto-scales across Pascal (`sm_61` GTX 1080/1070 via native `__dp4a` — see [SM61_DP4A_REPORT.md](docs/SM61_DP4A_REPORT.md)), Turing/Ampere/Ada (`sm_75`/`sm_86`/`sm_89`), and 8–128 GB Blackwell GPUs (bulk-loading all `10,240` experts into VRAM on 24 GB+ cards with zero CPU misses), includes `MADV_WILLNEED` missed-expert prefetch for 16 GB RAM hosts using `--expert-store mmap` (`+214.7%` cold-cache batched decode), and offers an opt-in async zero-VRAM **Intel NPU Vision** backend (`EXTENSA_NPU_VISION=1`, `0 MiB` VRAM borrowed, `-87.3 ms` multimodal TTFT).
- **Gives 100% of your GPU back when idle:** Pass `--idle-sleep 300` and Extensa tears down its CUDA context (`0 MiB` VRAM via `cudaDeviceReset()`) and releases host expert RAM while `/health` stays responsive (`"sleeping": true`), transparently reloading on the next request via sequential shard streaming with per-shard page-cache eviction (zero swap storm on 32 GB laptops).
- **Native 1M (`1,048,576`) elastic context, live NVMe cold-KV spill & lazy v3 page-deduped NVMe Radix Prefix Cache:** Keeps INT8 KV by default and falls back to Sign-Magnitude INT4 KV (`--kv-mode int4`, only 4 tail expert slots per 1K page, with a warning) only when the requested `--ctx` does not fit INT8 KV in VRAM, with **0 VRAM expert slots lost** from 128K to 1M (**`3,233` slots identical** at both `128K` and `1M`, `+38` extra hot slots via Blackwell NVFP4 `shared_expert` + Four-over-Six NVFP4 DFlash2), and auto-enables a `2,048 MiB` **lazy v3 content-addressed page-deduped NVMe Radix Prefix Cache** in `serve` when `>= 16 GiB` disk is free (`0 B` SSD writes during active chatting — flushing deduplicated `.kvpg` pages and compact leaf manifests only on `--idle-sleep`, clean shutdown, or RAM eviction; always overridable via CLI flags). Demand-paged KV allocates pages per chunk as your conversation grows, spills cold middle pages to pinned host RAM and seamlessly onto NVMe when RAM headroom tightens (preserving full RAM-pinned experts with zero OOM, backed by a VRAM-resident pooled FP8-TC QSA indexer + multi-CTA parallel radix top-k), tokenizes `960K`-token prompts in **`0.31s`** via linear O(N) RFC-3629 UTF-8 + `PCRE2_NO_UTF_CHECK` + JIT, and restores NVMe prefixes in **`75.6–90 ms` (`52K+ tok/s`)** at 8K or **`1.96s` (`236.5K tok/s`)** for `2.77 GiB` at 470K across `--idle-sleep` and server restarts.
- **Drop-in OpenAI + Anthropic-compatible server + Streaming Tool Calling & Structured JSON Outputs:** Streaming SSE `/v1/chat/completions`, OpenAI `/v1/responses`, and Anthropic Messages API `/v1/messages` + `/v1/messages/count_tokens`, `<think>` reasoning separation (with Anthropic `thinking.signature`), `reasoning_effort` / Anthropic `thinking` + `output_config.effort`, `developer` role, incremental streaming tool calls (`tools` / `tool_calls` / `tool_use` with multimodal `tool_result` image support, schema-aware typing, token-level forced `tool_choice`, and `parallel_tool_calls: false` / `disable_parallel_tool_use`), exact SSE `stop` / `stop_sequences` filtering, OpenAI `response_format` (`json_object` & `json_schema`) with **0.00 ms grammar-forced speculation** (keeping `<think>` unconstrained), non-blocking accept + bounded I/O reader pool + total header/body deadlines, `Transfer-Encoding: chunked` + `Expect: 100-continue` + mid-prefill/decode client disconnect cancellation, live `/metrics` JSON telemetry, and length-hiding constant-time `Authorization: Bearer` / `x-api-key` auth (`--api-key-file`, multi-key rotation, CORS off by default via `--cors-origin`).

---

## Benchmarks (RTX 5060 Laptop · 8 GB VRAM · `v0.7.3`)

Measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (`sm_120a`, 115W, 7.62 GiB usable VRAM, 384 GB/s GDDR7) + **Intel Core Ultra 7 255H** (6P+8E AVX-VNNI + Intel NPU, 32 GB DDR5) + NVMe SSD, running [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (**`--ctx 131072`–`1048576`** with auto-selected `int4` KV and identical **`3,247`** VRAM expert slots; raw Hugging Face safetensors, zero conversion):

| Engine | Hardware | VRAM | Everyday & Long-Ctx Decode (`c=1`) | Cold Prefill & NVMe Restore | Notes |
|---|---|---:|---:|---:|---|
| **Extensa `v0.7.3` (8-CTA NVFP4 + Q6_32 + FP8/FP4-TC + DFlash2)** | **RTX 5060 Laptop** | **8 GB** | **160.7 tok/s** 6-prompt `T=0.7` mean (`+18.9%` vs `v0.7.2`)<br>(**`202–220`** `T=0.7` code · **`329`** 2-turn edits · **`154–163`** @ 8.4K · **`155.9`** @ 470K) | **5,200–5,393 tok/s** @ 8.4K (`1.55–1.60s`, `-30 ms` ABBA)<br>(`5,659` `prompt_8k` · `2,497` @ 470K · **`236.5K`** NVMe restore) | **`0.0226` ALL / `0.0159` sparse KLD** · **1M ctx (`3,247` slots, `0` lost)** · cross-req suffix cache · opt-in `--spec-relaxed` |
| `llama.cpp` (`UD-IQ2_XXS` 2-bit) | RTX 5060 Laptop | 8 GB | 44–51 tok/s | ~100–200 tok/s | Heavy 2-bit quantization loss, short context |
| `llama.cpp` (`Q4_K_XL` 4-bit hybrid) | RTX 5060 / 5060 Ti | 8–16 GB | 10–15 tok/s | 25–35 tok/s | Full 4-bit quality, bottlenecked by CPU MoE offload |
| `vLLM` / `SGLang` | Datacenter / 24 GB+ | 24–80 GB | 50–160 tok/s | fast | Multi-user serving engines; cannot load on 8–16 GB GPUs |

> **Honest `v0.7.3` receipts & verified fidelity:** Measured on `v0.7.3` on an 8 GB RTX 5060 Laptop (`30 GiB` usable RAM, `--kv-mode int4 --dflash`, strict 8/8 experts, zero lossy routing): **`v0.7.3`** ships **8-CTA/SM Streaming Blackwell NVFP4 MoE Decode** (`EXTENSA_MOE_STREAM8=1`, 64 regs / 0 B spill / 0 global `atomicAdd`s, **`+22.1%`** alone), **strictly lossless `0.60 / 0.90` Per-Slot Draft Shaping** (`EXTENSA_DRAFT_SHAPING=1`, 0% TVD bias, **`+13.8%`** stacked on 6-prompt `T=0.7`), **Top-8-Before-Softmax MoE routers** (`256 → 8 expf()`, exact IDs), a thread-safe **Cross-Request Suffix Cache** (`EXTENSA_SUFFIX_CACHE=1`, 0% TVD, **329.0 tok/s** 2-turn coding edits), **Chunk-64 Schur-TC GDN WY V4 prefill** (`EXTENSA_GDN_WY_V4=1`, `-15.0 ms` ABBA on 8.4K), **QSA 12-bit fused radix indexer + 16-lane parallel block union merge + 4Q/CTA `BN=64` FP8 `QK^T`** (`EXTENSA_QSA_PREFILL_V2=1` + `EXTENSA_QSA_MERGE16=1`, `-10.0 ms` ABBA), **Blackwell `discard.global.L2` (`l2.cuh`)** (`EXTENSA_PREFILL_L2_DISCARD=1`, `-5.0 ms` ABBA), DFlash2 stack-spill & top-20 `shfl_up` micro-fixes, and opt-in **`--spec-relaxed TAU[/H]`** (strictly OFF by default). On a balanced **6-prompt unprofiled `T=0.7` interactive suite** (`256 tok` each: 2 creative `101.6 / 105.3`, 2 technical Q&A `165.2 / 170.5`, 2 coding `219.8 / 201.9`), `v0.7.3` averages **`160.72 tok/s`** (median **`167.86 tok/s`**) vs `v0.7.2`'s `135.12 tok/s` (**`+25.59 tok/s` / `+18.9%`** lossless; coding **`+25%` to `+38%`**; persistent `serve` 2-turn coding edits **`225.9 → 329.0 tok/s`**). Live 8.4K prefill (`8,360` tok technical corpus) reaches **`5,200.4 tok/s`** (`1.60s`, peak `5,285.5 tok/s` unprofiled / `5,393.1 tok/s` profiled; `5,659 tok/s` / `1.49s` on `v0.7.0` `prompt_8k.txt`). Five levers that regressed live 8 GB RTX 5060 A/B/B/A (`EXTENSA_CAUSAL_TRIM`, `EXTENSA_DECODE_GRAPH`, `EXTENSA_STOCH_TREE`, `EXTENSA_PREFILL_HC_FP8TC`, `EXTENSA_MOE_PREFILL_FP4_2TERM`) were honestly gated OFF by default (remaining opt-in via env vars and documented in [DEAD_ENDS.md](docs/DEAD_ENDS.md)). **Hard Lossless KLD** (`<= 0.025` vs raw `BF16 + INT8_KV` gold, `n=3,173` positions) improved to **`0.0226`** ALL (`99.87%` top-5, vs `v0.7.2`'s `0.0235`) and **`0.0159`** sparse tail `[2048:]` (`99.82%` top-5, vs `0.0166`), with **`0.0247`** dense (`100.00%` top-5), 0 warnings across `sm_75` and `sm_120a`, and full `./build/extensa-test` PASS (including permanent prefill MoE/HC/QSA/GDN-V4 suites). Long-context 470K/650K NIAH, v3 lazy NVMe prefix cache (`236.5K tok/s` 470K restore), `0 MiB` `--idle-sleep`, and Pascal `sm_61` (`~75 tok/s`) remain verified — see [SM61_DP4A_REPORT.md](docs/SM61_DP4A_REPORT.md).

---

## Quickstart

### Requirements
- **Linux x86_64** or **Windows 10/11 x64 (native MSVC + Ninja + IOCP)** with an **NVIDIA GPU** from **Blackwell (`sm_120a`: RTX 5060–5090 / PRO 5000, primary target)**, **Ada/Ampere (`sm_89`/`sm_86`: RTX 40xx/30xx)**, or **Pascal (`sm_61`: GTX 1080/1070 via native `__dp4a`, CUDA 12.x)** — auto-detected by `configure.py` (≥ 8 GB VRAM)
- **x86_64 CPU** with `AVX2` + `FMA` + `F16C` (AMD Ryzen & Intel Haswell+; `AVX-VNNI` auto-detected when available, zero-Port-5 interleaved non-VNNI AVX2 path on older CPUs; 32 GB+ system RAM recommended for 8–16 GB GPUs, or `--expert-store mmap` on 16 GB hosts)
- **Build tools (Linux):** CUDA Toolkit 13.0+ for Blackwell (12.x for `sm_61`/`sm_86`/`sm_89`), `g++` (C++20), `ninja`, `liburing`, `libpcre2`, and `python3` (only to generate `build.ninja`)
  - **Arch / Omarchy:** `sudo pacman -S ninja liburing pcre2`
  - **Ubuntu / Debian:** `sudo apt install ninja-build liburing-dev libpcre2-dev`
  - **Fedora:** `sudo dnf install ninja-build liburing-devel pcre2-devel`
- **Build tools (Windows):** Visual Studio 2022/2026 (`cl.exe` x64, works in PowerShell, Developer Prompt, or MSYS2/UCRT64), CUDA Toolkit 12.x/13.0+, `ninja`, `python3`, and `pcre2` (via `vcpkg install pcre2:x64-windows-static` or `pcre2:x64-windows`; CI-verified across `dynamic-md`, `static-mt`, and `pascal-sm61`)
- **Model weights (~46 GB NVMe total):**
  - Target (`~44 GB`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - Drafter (`~2 GB`, optional, strongly recommended): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Filesystem tip:** Pass `--buffered-ple` if your filesystem does not support `O_DIRECT` (ZFS, overlayfs, tmpfs, or WSL2).

### 1. Build & Download Weights
```bash
git clone https://github.com/dialectmaterial/extensa.git
cd extensa

# Generate build.ninja and compile build/extensa + build/extensa-test
python3 configure.py --models=qwen4_moe
ninja

# Download raw Hugging Face safetensors (no conversion or repacking needed)
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ~/.local/share/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.local/share/models/qwen4-35b-a3b-dflash2
```

#### Windows (Native MSVC + Ninja + IOCP)
Open an **x64 Native Tools Command Prompt for VS 2022** (or run `vcvars64.bat`, or source MSVC + CUDA into an MSYS2/UCRT64 shell), install PCRE2 with `vcpkg`, and build natively:
```bat
:: Recommended: static MSVC runtime (/MT) + static PCRE2 (no pcre2-8.dll / vcruntime DLL dependency; works in PowerShell & MSYS2)
vcpkg install pcre2:x64-windows-static
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
build\extensa-test.exe

:: Or dynamic (/MD + pcre2-8.dll on PATH):
vcpkg install pcre2:x64-windows
python configure.py --models=qwen4_moe --pcre2-dir C:\vcpkg\installed\x64-windows
ninja
```
Windows uses native **IOCP overlapped async I/O** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, or `--buffered-ple`), **Winsock2** (`WSAPoll`), `CreateFileMappingA`/`MapViewOfFile`, `GetLogicalProcessorInformationEx` hybrid P+E core discovery, and dynamic `vulkan-1.dll` loading for opt-in Vulkan iGPU offload (`EXTENSA_IGPU=1`).

### 2. Start the OpenAI + Anthropic-Compatible Server
```bash
./build/extensa serve ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --host 127.0.0.1 --port 8087 \
  --ctx 131072 --idle-sleep 300 \
  --model-name extensa-qwen4
```

Point any OpenAI-compatible client (Open WebUI, Pi, OpenCode, `curl`, Python SDK) at `http://127.0.0.1:8087/v1`, any Anthropic Messages client (Claude Code, Anthropic SDKs) at `http://127.0.0.1:8087`, or inspect live engine telemetry at `GET http://127.0.0.1:8087/metrics`.

### 3. Or Run One-Shot CLI
```bash
# Greedy speculative generation
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Write a clean C++20 lock-free ring buffer." \
  --effort low --temp 0.0 --max-tokens 512

# Grammar-constrained JSON Schema output (0.00 ms forced schema-key drafting)
printf '{"type":"object","properties":{"name":{"type":"string"},"version":{"type":"string"}},"required":["name","version"]}\n' > schema.json
./build/extensa generate ~/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 \
  --prompt "Return name and version for Extensa." \
  --json-schema schema.json --effort off --temp 0.0

# Inspect model shards, VRAM budget, and expert slot allocation
./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4 --ctx 16384

# Run unit & GPU/Vulkan/NPU kernel parity tests (127/127)
./build/extensa-test
```

---

## How It Works

1. **Three-Tier Memory Hierarchy (VRAM + 2 MiB THP Pinned RAM + NVMe `io_uring`)**
   - **VRAM (`< 7.6 GiB`):** Holds all dense layers (`Q6_32` for GDN/QSA/HC/`lm_head`, Blackwell NVFP4 `shared_expert`), Four-over-Six NVFP4 DFlash2 drafter, FP16 transposed GDN states, elastic INT4/INT8 KV, and **up to `3,233` hot MoE experts** (`3,233` identical at `--ctx 131072` and `1048576` with `--kv-mode int4` and `V=16`, `+38` extra slots via NVFP4 `shared_expert` + DFlash2) via deferred cache sizing (`--vram-headroom 64`), borrowed prefill scratch/cuBLAS workspace, pre-warmed `.extensa-warm-cache.bin`, prompt-seeded warm-start, O(log N) indexed binary min-heap LRFU eviction, and reuse-gated off-path promotion swaps.
   - **2 MiB THP Pinned Host RAM (`~16.9 GiB`, or `--expert-store mmap`):** Maps all 10,240 NVFP4 routed experts (`posix_memalign` + `madvise` THP + `cudaHostRegister`, or read-only file-backed `mmap` with `MADV_WILLNEED` missed-expert prefetch overlapping GPU hits on 16 GB RAM hosts) + DFlash2's GPU-mapped rank-256 selector codebooks + cold KV overflow pages + deduplicated **Radix Prefix Cache** (`1.5 GiB` unique RAM cap). On `--idle-sleep` wake, streams expert shards sequentially and evicts OS page cache per shard to prevent swap storms.
   - **NVMe SSD (`19.1 GiB`):** Streams the FP8 Per-Layer Embedding (PLE) n-gram table (supporting both F32 & BF16 `weight_scale` checkpoints) via `io_uring O_DIRECT` overlapped inside Layer 0, fronted by a 64 MiB default in-RAM direct-mapped PLE cache.
2. **Sector-Aligned `Q6_32` Dense & Screened Output Head + Fused On-GPU Sampling & Block Verification**
   - Quantizes GDN, QSA, PLE, `hc.down`, and `lm_head` on-load from BF16 into sector-aligned `Q6Block1024` (`6.25 bpw`, `1.5×` lower quantization error than row-scaled FP8) — freeing **+246 extra VRAM expert slots** while using bit-exact bit-plane screening on `lm_head` (`0 B` extra VRAM) plus zero-loop 16-rows/CTA fused argmax (`~0.4–0.5 ms/r` saved), paired with raw-logit `apply_repetition_penalty_batch`, 64-tile warp-bitonic `topk_batch_f32` (`<= 4 KB` D2H), rollback-safe `__host__ __device__` `Philox4x32-10` RNG, and GPU **Sun et al. Block Verification** (`96 B` D2H).
3. **DFlash2 + Dual-Branch Tree Speculation, O(1) Suffix Automaton (`V=16`) & JSON Schema Grammar**
   - Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (Four-over-Six NVFP4 projections saving `-7.8 MiB`, 2-term FP16-exact TC 2K SWA at `3.17×` faster 2K SWA / `-16%` 8.4K draft time, fused `Gate+Up+SwiGLU`, dynamic 512-token supplement, online speculative draft-width cost model, opt-in rejected-row re-anchoring, and GPU deterministic/stochastic rank-256 selectors inside cached `cudaGraphExec_t`) fed by **layer `L+1`'s learned Hyper-Connection mixed attention inputs**.
   - Pairs DFlash2 with **Dual-Branch Tree Speculation** (`EXTENSA_TREE_SPEC`, verifying primary + runner-up/SAM Branch B in the same batched pass with automatic Branch-B KV compaction), a zero-VRAM **O(1) Online Suffix Automaton (SAM)** over up to 256K tokens widening the verify window to `V=16` with prompt-vs-self-aware **SAM-skip DFlash2** (`324–342 tok/s` on byte-identical verbatim code edits, `240 tok/s` greedy JSON), and a compiled **JSON / JSON-Schema Pushdown Automaton** that injects deterministic schema tokens at `0.00 ms` draft cost while keeping `<think>...</think>` reasoning unconstrained.
4. **ReplaySSM FP16 Transposed Gated DeltaNet & Immutable Conv/PLE Replay**
   - Stores persistent GDN state in transposed FP16 `[h_v, 128(dv), 128(dk)]` (freeing ~30 MiB VRAM / `+17` expert slots and doubling prefix-cache GDN capacity) while running pure FP32 recurrence and ReplaySSM verification in registers via 16-lane `LDG.128`/`STG.128` coalesced kernels (`1.35×–1.50×` GDN decode speedup) up to `V=16`, committing only the accepted prefix — eliminating verification snapshot buffers and redundant D2D copies.
5. **Dual-Bus Hybrid MoE (CUDA + `cpu_nvfp4` V2 + WaitPkg + Opt-In Vulkan iGPU / Intel NPU Vision) & 5,659 tok/s Blackwell FP8+FP4 Prefill**
   - **Decode:** 40 KB device `expert_to_slot` mirror + `0.00e+00` bit-exact per-layer decode fusions (`EXTENSA_DECODE_FUSE_V2=1`, `-113` launches/round across router/plan, PLE norm/gate, and MoE combine+residual) launches indirect Blackwell FP16 Tensor Core grouped NVFP4 GPU hits immediately behind NVFP4 `shared_expert` (zero host sync, with Blackwell Programmatic Dependent Launch and selective multi-token PCIe miss-splitting + promote-in-place for `cnt >= 4` misses), overlapped concurrently with the **`cpu_nvfp4` V2** (`EXTENSA_CPU_MOE_V2=1`, default on) CPU miss tier on zero-cliff partial 2 MiB THP pinned memory (or `MADV_WILLNEED`-prefetched `mmap` store): sysfs P+E topology-aware (excluding LP-E), 16-wide F16C UE4M3 scale decode + unified zero-Port-5 interleaved VNNI/AVX2 kernels, P-core-weighted pipelined Stage 5→6 scheduling with `ng32` Stage-6 specialization (`80 GB/s` on 14T, cutting `cpu_bubble` `-53%` to `-78%`), and **WaitPkg low-power waits** (`EXTENSA_CPU_SPIN_MODE=auto`: `UMONITOR`/`UMWAIT C0.1` on CPU MoE workers + `TPAUSE C0.2` on CUDA sync). Optionally split MoE misses onto an integrated GPU via zero-copy **Vulkan (`EXTENSA_IGPU=1`, requiring `subgroupSize=32`, runtime `dlopen` of `libvulkan.so.1`)** or offload multimodal Qwen4 ViT + PatchMerger asynchronously onto an **Intel NPU (`EXTENSA_NPU_VISION=1`, runtime `dlopen` of `libopenvino_c.so`, disk-cached `.blob`s, `0 MiB` VRAM borrowed, `-87.3 ms` multimodal TTFT)**. On Pascal (`sm_61`), routes cleanly through dedicated `src/ops/gemv_sm61.cu` `__dp4a` kernels.
   - **Prefill:** Dynamic up-to-16K mega-batch borrows tail expert slots to run **`cublasLt` FP8-E4M3 Tensor Core** dense projections, **HC-V2 streaming-R + fused mix-quant + SwiGLU-FP8**, **2-pass Chunk-32 Single-FP16 4-CTA WY V3 GDN** with 1024-token FP16 super-tile chaining, **batched `16×64` FP8-TC QSA indexer + warp-aggregated radix top-k + 4Q/CTA dense & pipelined 2Q/CTA sparse FP8-TC attention** with fused norm + Q-sigmoid gate (zero extra `n_borrow`), **persistent 8-worker pipelined `io_uring` PLE** (`ple: 158.6 → 11.2 ms`, `ple_wait = 0.0 ms`), **Zipf-split `N=128/K=128` W4A4 NVFP4 grouped MoE** with batched cross-layer PCIe DMA and wave ordering, and **overlapped tail `restore`** (**`5,659 tok/s`** cold 8.4K prefill in **`1.49s`**, peak `5,675 tok/s`).
6. **Native 1M Elastic Context, Live NVMe Cold-KV Spill & Lazy v3 Page-Deduped NVMe Radix Prefix Cache**
   - Hardware auto-config keeps `int8` KV (7 slots/1K page) and selects Sign-Magnitude Group-32 INT4 KV (`--kv-mode int4`, **4 slots/1K page**, `15.2 KB` SMEM 4 CTAs/SM 6-split decode) only when the requested `--ctx` does not fit INT8 KV in VRAM (printing a warning; an explicit `--kv-mode` always wins), allocating **1,024-token pages** per prefill chunk (`0 MiB` static KV reservation, **0 VRAM expert slots lost** from 128K to 1M). Cold middle pages spill first to pinned host RAM and then automatically onto an unlinked NVMe spill file when OS `MemAvailable` drops below `2.5 GiB` (keeping all RAM-pinned experts intact with zero OOM, demand-paging selected slices back on the fly, and reclaiming all handles/temp files on reset). Above `128K`, a **multi-CTA 11+11+10-bit parallel QSA radix top-k** kernel (`8.5×` @ 256K / `11.0×` @ 512K / `13.15×` @ 1M bit-exact speedup), sub-tiled prefill `d_t_idx_scores` (`-114` borrowed slots @ 1M), high-pos **FP64 RoPE** (`>= 256K`, `< 4.8e-7` error), and **linear O(N) RFC-3629 UTF-8 + `PCRE2_NO_UTF_CHECK` + JIT tokenization** (`960K` tokens in `0.31s`) keep 512K–1M interactive without touching `<= 128K` fast paths.
   - Stores shared system/developer and multi-turn chat prefixes in an SGLang-style **Radix Prefix Cache** (`shared_ptr` 1K KV pages, leaf-LRU eviction, `1.5 GiB` unique RAM cap). In `serve` mode with `>= 16 GiB` free disk, auto-enables a `2,048 MiB` **lazy v3 content-addressed page-deduped NVMe disk cache** (`--prefix-cache-disk-mib`, `--prefix-cache-dir`, default `$XDG_CACHE_HOME/extensa/prefix-cache`) storing deduplicated 1K pages in `pages/<hash>.kvpg` + compact `.ecpk` leaf manifests with `0 B` SSD writes during active turns (flushing only on `--idle-sleep`, clean shutdown, or RAM eviction), FP16-GDN state tags, checksum/fingerprint/KV-mode validation, LRU eviction, and a `>= 4 GiB` free-space guard — restoring 8K prefixes in **`75.6–90 ms` (`52K+ tok/s`)** and `2.77 GiB` 470K checkpoints in **`1.96s` (`236.5K tok/s`)** across `--idle-sleep` or server restarts.

---

## Configuration & CLI Reference

<details>
<summary><strong>Click to expand CLI flags, environment overrides & HTTP endpoints</strong></summary>

### Subcommands
- `extensa inspect      <model_dir> [--ctx N]` — Print tensor inventory, VRAM budget, and expert cache slot count
- `extensa tokenize     <model_dir> (--prompt TEXT | --prompt-file PATH) [--effort xhigh|high|low|off]` — Inspect exact BPE + chat-template token IDs
- `extensa load-test    <model_dir> [--ctx N] [--buffered-ple]` — Benchmark cold load & warm-cache hydration
- `extensa generate     <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [options]` — One-shot CLI generation
- `extensa dump-logits  <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32 [--ctx N]` — Dump per-token FP32 logits (combine with `EXTENSA_DENSE_BF16=1` for KLD scoring)
- `extensa serve        <model_dir> [options]` — OpenAI + Anthropic-compatible HTTP/SSE server

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter checkpoint |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`, e.g. `Qwen4-35B-A3B-omp-v3-lora`) on-load into dense BF16 weights before quantization (`0 B` extra VRAM, `0%` decode overhead; `qwen4_moe`) |
| `--spec-window <N>` | `8` | Maximum DFlash2 speculative verification window (SAM `match_len >= 8` widens up to `V=16`) |
| `--spec-relaxed <TAU[/H]>` | off (`0`) | Opt-in entropy-gated relaxed speculative acceptance (`EXTENSA_SPEC_RELAXED`; strictly OFF by default) |
| `--ctx <N>\|auto` | `auto` for `serve`, `16384` otherwise | Maximum context length (`auto`: the largest context whose INT8 KV fits in VRAM after expert-cache sizing, printed at startup) (elastic demand-paged INT8/INT4 KV + host/NVMe cold-KV spill up to `1M` / `1,048,576`; `0` VRAM expert slots lost vs 128K) |
| `--kv-mode int8\|int4` | auto (`int8`; `int4` with a warning only when an explicit `--ctx` does not fit INT8 KV in VRAM) | QSA KV cache format (`int8` = 7 expert slots/1K page; `int4` = sign-magnitude Group-32 INT4 KV at 4 slots/1K page with FP8-TC compressed QSA indexer; explicit flag always wins; `qwen4_moe`) |
| `--vram-headroom <MiB>` | `64` | Free VRAM headroom reserved for desktop/compositor before sizing the expert cache |
| `--ple-cache-mb <N>` | `64` | Direct-mapped in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2) |
| `--effort <level>` | `low` | Qwen4 reasoning effort: `off` \| `low` \| `high` \| `xhigh` |
| `--temp <F>` / `--top-p <F>` / `--top-k <N>` | `0.0` (`0.7` in `serve`) / `0.95` / `40` | Sampling parameters (`0.0` = exact greedy) |
| `--rep-penalty <F>` / `--seed <N>` | `1.0` / `42` | On-GPU raw-logit repetition penalty & deterministic Philox4x32-10 RNG seed (`generate`; random per request in `serve` when omitted) |
| `--prompt-file` / `--prompt-ids-file` | none | Load raw/chat prompt from file or pre-tokenized comma/space-separated token IDs (`generate`, `dump-logits`) |
| `--max-tokens <N>` | `128` | Maximum generated tokens (`generate`) |
| `--json-object` / `--json-schema <PATH>` | off | Enforce valid JSON object or OpenAI JSON Schema via compiled PDA with `0.00 ms` forced-token speculation (`generate`) |
| `--host` / `--port` | `127.0.0.1` / `8087` | Bind address and TCP port (`serve`) |
| `--model-name <ID>` | `qwen4-35b-a3b` | Model ID advertised by `/v1/models` |
| `--api-key-file <PATH>` | none | Constant-time `Authorization: Bearer <key>` or `x-api-key: <key>` auth on `/v1/*` and `/metrics` (`/health` stays open) |
| `--idle-sleep <SEC>` | `0` (off) | Release 100% of VRAM & host experts after `SEC` idle seconds; auto-wake on next request |
| `--prefix-cache-disk-mib <N>` | auto (`2048` in `serve` if `>= 16 GiB` free disk; `0` in CLI) | NVMe disk budget in MiB for persisting `>= 2,048`-token v3 page-deduped Radix Prefix Cache checkpoints across `--idle-sleep` and server restarts (lazy write-back default: `0 B` SSD writes during active turns; pass `0` to disable; LRU eviction, always leaves `>= 4 GiB` free disk space; `qwen4_moe`) |
| `--prefix-cache-dir <PATH>` | `$XDG_CACHE_HOME/extensa/prefix-cache` | Directory for persistent Radix Prefix Cache checkpoints when `--prefix-cache-disk-mib > 0` (falls back to `~/.cache/extensa/prefix-cache`) |
| `--expert-profile <PATH>` | `<model_dir>/.extensa-warm-cache.bin` | Pre-warmed `40×256` hot-expert profile path |
| `--buffered-ple` | off (`O_DIRECT`) | Use buffered page-cache I/O instead of `O_DIRECT` for the NVMe PLE table |
| `--expert-store ram\|mmap` | `ram` | `mmap` is an opt-in fallback for hosts with less RAM than the 16.9 GiB expert arena: experts are packed once into a derived, deletable 16.9 GiB cache file and mapped read-only with `MADV_WILLNEED` missed-expert prefetch overlapping GPU hits in decode and hybrid CPU prefill, so the page cache backs them instead of swap. Needs that much free disk. Linux only for now (rejected on Windows); the default `ram` path is unchanged |
| `--expert-store-path <PATH>` | `<model_dir>/.extensa-expert-store.bin` | Expert store location (falls back to `$XDG_CACHE_HOME/extensa/` when `<model_dir>` is read-only) |
| `--raw` / `--profile` | off | Skip chat template framing / print per-component & 40-layer GPU/CPU join latency buckets (`generate`) |

### Environment Overrides
- `EXTENSA_CPU_THREADS` — Override AVX2/AVX-VNNI CPU MoE worker thread count (default: auto physical-core discovery — hybrid Intel P+E excluding LP-E, or 1 thread per physical core on non-hybrid SMT CPUs via sysfs `thread_siblings_list`, capped at 16; explicit override allowed up to `hardware_concurrency`)
- `EXTENSA_CPU_MOE_V2` — Toggle `v0.5.0` `cpu_nvfp4` V2 interleaved F16C/VNNI kernels + P-core-weighted pipelined Stage 5→6 schedule + `ng32` Stage-6 specialization (default: `1`; set `0` for V1 A/B benchmarking)
- `EXTENSA_CPU_SPIN_MODE` — WaitPkg CPU MoE worker & CUDA sync wait policy: `auto` (default: `UMONITOR`/`UMWAIT C0.1` + `TPAUSE C0.2` when CPUID WaitPkg is supported, else `short`), `tpause`, `short`, or `legacy` (original busy-spin)
- `EXTENSA_NPU_VISION` — Opt-in async zero-VRAM Intel NPU Vision ViT + PatchMerger backend (`1`/`0`, default: `0`; runtime `dlopen` of `libopenvino_c.so`, zero build deps, `0 MiB` VRAM borrowed, automatic CUDA fallback for unsupported patch counts or non-NPU hosts)
- `EXTENSA_NPU_VISION_PREC` / `EXTENSA_NPU_VISION_MAX_PATCHES` / `EXTENSA_NPU_VISION_CACHE_DIR` — Configure Intel NPU Vision precision (`w8a16` default or `fp16`), max padded patch bucket (`2048` default, `256..3200`), and compiled `.blob` cache directory (default `$XDG_CACHE_HOME/extensa/npu-vision`)
- `EXTENSA_IOURING_TIMEOUT_MS` — Override `io_uring` CQE wait timeout in milliseconds before falling back to `pread()` (default `10000` ms)
- `EXTENSA_PLE_CACHE_MB` — Override default in-RAM PLE row cache size in MiB (`1–256`, rounded down to a power of 2; overridden by `--ple-cache-mb`)
- `EXTENSA_VRAM_HEADROOM_MIB` — Override `--vram-headroom` (`16–1024` MiB, default `64`)
- `EXTENSA_VRAM_KV_PAGES` — Override maximum resident hot VRAM KV page count before spilling cold pages to pinned RAM
- `EXTENSA_KV_NVME_SPILL` — Toggle live NVMe cold-KV spill when OS `MemAvailable` drops below `2.5 GiB` (`1`/`0`, default: `1`; preserves RAM-pinned experts with zero OOM and reclaims temp files on reset)
- `EXTENSA_KV_HOST_CAP_PAGES` — Override maximum pinned host-RAM KV page count before spilling cold pages to NVMe (default: auto at `2.5 GiB` OS RAM headroom; set `0` to force direct VRAM → NVMe spill)
- `EXTENSA_KV_SPILL_DIR` — Override directory for unlinked NVMe cold-KV spill temp files (default: prefix-cache dir, `$XDG_CACHE_HOME/extensa/kv-spill`, or system temp dir; enforces `>= 4 GiB` free disk floor)
- `EXTENSA_QSA_RADIX_PAR` — Toggle multi-CTA 11+11+10-bit parallel QSA radix top-k for `> 128K` context (`1`/`0`, default: `1`; `8.5×` @ 256K / `11.0×` @ 512K / `13.15×` @ 1M bit-exact speedup, untouched `<= 128K`)
- `EXTENSA_MAX_VRAM_SLOTS` — Cap allocated VRAM expert cache slots (useful for simulating smaller GPUs)
- `EXTENSA_SHARED_NVFP4` — Toggle Blackwell NVFP4 `shared_expert` packing (`1`/`0`, default: `1` on `sm_100+`, auto `0` on `<sm_100` or under `EXTENSA_DENSE_BF16=1`; frees `-55.5 MiB` / `+33` VRAM expert slots while keeping GDN, QSA, HC, and `lm_head` strictly `Q6_32`)
- `EXTENSA_DF2_FAST` — Master toggle for `v0.7.0` lossless DFlash2 accelerations including 2-term FP16-exact TC 2K SWA (`3.17×` faster on 2K SWA, `-16%` 8.4K draft time) and NVFP4 projections (`1`/`0`, default: `1`)
- `EXTENSA_DF2_NVFP4_ALL` — Toggle Four-over-Six NVFP4 packing for all DFlash2 projections (`1`/`0`, default: `1` when `EXTENSA_DF2_FAST=1`; frees `-7.8 MiB` VRAM for `+5` extra hot expert slots)
- `EXTENSA_SAM_SKIP_DRAFT` — Toggle prompt-vs-self-aware SAM-skip DFlash2 controller (`1`/`0`, default: `1`; skips redundant DFlash2 passes on high-confidence verbatim suffix matches for `324–342 tok/s` byte-identical code edits and `240 tok/s` greedy JSON with zero prose/stochastic regression)
- `EXTENSA_DECODE_FUSE_V2` — Toggle `0.00e+00` bit-exact per-layer decode fusions (`-113` launches/round across router/plan, PLE norm/gate, and MoE combine+post-residual RMSNorm; `1`/`0`, default: `1`)
- `EXTENSA_PREFILL_V2` — Master toggle for `v0.7.0` prefill pipeline: persistent 8-worker pipelined `io_uring` PLE (`158.6 → 11.2 ms`, `ple_wait = 0.0 ms`), HC-V2 streaming-R + fused mix-quant + SwiGLU-FP8, and overlapped tail `restore` (`1`/`0`, default: `1`; set `0` to restore exact `v0.6.0` path for A/B/B/A benchmarking)
- `EXTENSA_TREE_SPEC` — Set to `0` to disable Dual-Branch Tree Speculation (default: `1`)
- `EXTENSA_BLOCK_VERIFY` — Set to `0` to disable Sun et al. Block Verification on stochastic decoding (default: `1`)
- `EXTENSA_STOCH_DRAFT` / `EXTENSA_DRAFT_T_MULT` — Control stochastic DFlash2 drafting and draft temperature multiplier
- `EXTENSA_DRAFT_VOCAB` — Override DFlash2 draft head shortlist size (`32768`, `81920`, or `0` for full 248K)
- `EXTENSA_CPU_SELECTOR` — Set to `1` to force CPU rank-256 DFlash2 candidate selector instead of GPU-mapped selector
- `EXTENSA_GPU_PREFILL_MIN` — Minimum prompt token count to activate layerwise PCIe streaming GPU prefill (default `96`)
- `EXTENSA_PREFILL_FP8_TC` / `EXTENSA_PREFILL_FP8_FAST_ACCUM` — Toggle Blackwell `cublasLt` FP8-E4M3 dense prefill (default `1`; auto-disabled under `EXTENSA_DENSE_BF16=1`)
- `EXTENSA_PREFILL_FP4_TC` / `EXTENSA_PREFILL_FP4_TC_N128` / `EXTENSA_PREFILL_CPU_SHARE` — Control Blackwell W4A4 NVFP4 prefill MoE (`N=128/K=128` default `1`) and hybrid CPU prefill offload share on unpinned layers
- `EXTENSA_QSA_LEGACY` / `EXTENSA_GDN_WY_LEGACY` / `EXTENSA_GDN_STATE_FP32` — Set to `1` to fall back from `v0.4.0` Phase 8A batched FP8-TC QSA prefill, Phase 8B 2-pass Single-FP16 WY GDN prefill, or Phase 9B FP16 transposed GDN state for A/B/B/A benchmarking
- `EXTENSA_IGPU` / `EXTENSA_IGPU_FRAC` / `EXTENSA_IGPU_MIN_U` — Opt-in zero-copy Vulkan integrated GPU MoE co-processor (`EXTENSA_IGPU=1`, default fraction `0.45` or `1.0` for low-CPU-load mode, minimum unique misses `8`)
- `EXTENSA_DENSE_BF16` — Set to `1` to keep dense weights in raw BF16 for reference KLD measurement
- `EXTENSA_DISABLE_THP_PIN` — Set to `1` to disable 2 MiB THP pinned host arena registration
- `EXTENSA_FAST_LOAD` / `EXTENSA_LOAD_PROFILE` — Toggle overlapped GPU-wake + multi-threaded `O_DIRECT` single-pass shard loading (default: `1`; set `0` for legacy sequential loader) and optional per-phase load timing diagnostics (`1`/`0`, default: `0`)
- `EXTENSA_EXPERT_STORE` / `EXTENSA_EXPERT_STORE_PATH` — Same as `--expert-store` / `--expert-store-path` (the flags win)
- `EXTENSA_EXPERT_STORE_MADV` — `madvise` hint for the mapped expert store: `random` (default), `normal` or `sequential`
- `EXTENSA_PREFIX_CACHE_DISK_MIB` / `EXTENSA_PREFIX_CACHE_DIR` — Same as `--prefix-cache-disk-mib` / `--prefix-cache-dir` (CLI flags win); stores checkpoints in v3 content-addressed page-deduped format (`pages/<hash16>-<bytes>.kvpg` + compact `.ecpk` manifests, auto-purging stale v1/v2 files and unreferenced `.kvpg` pages)
- `EXTENSA_PREFIX_CACHE_WRITE_MODE` — Disk prefix-cache write policy: `lazy` (default: 0 SSD writes during active turns, flushing leaf checkpoints on `--idle-sleep`, clean `SIGTERM`/`SIGINT` shutdown, or RAM eviction; throttles `> 1.5 GiB` streaming saves to `>= 16,384` new tokens and `>= 60s`) or `eager` (immediate per-turn persistence for testing/rollback)

### HTTP Endpoints
- `POST /v1/chat/completions` — OpenAI chat completions (SSE streaming, `<think>` separation, `reasoning_effort`, `developer` role, incremental streaming `tools` / `tool_calls` & `tool` messages, token-level forced `tool_choice` (`none` / `auto` / `required` / named function) + `parallel_tool_calls`, exact SSE `stop` sequences, `seed`, `repetition_penalty`, `stream_options.include_usage`, `response_format`: `json_object` / `json_schema`)
- `POST /v1/messages` — Anthropic Messages API (SSE `message_start` / `content_block_*` / `message_delta` / `message_stop` & non-streaming JSON, `system` string/blocks, `thinking` + `output_config.effort`, incremental streaming `tool_use` / `tool_result`, `tool_choice` (`auto` / `none` / `any` / `tool`) + `disable_parallel_tool_use`, `stop_sequences`, `x-api-key` auth, Anthropic-formatted JSON errors)
- `GET /v1/models` — Active model metadata (non-blocking fast path)
- `GET /metrics` — Live JSON telemetry: active expert slots, overall & decode-only expert hit rates, speculative acceptance / Branch B wins / grammar-forced tokens, and Radix Prefix Cache deduplication stats
- `GET /health` · `GET /` — Non-blocking health & sleep-state probe (never blocks during prefill, generation, or sleep)
- **HTTP/1.1 transport:** Supports `Content-Length` and RFC 9112 `Transfer-Encoding: chunked` request bodies (32 MiB limit with `413 Payload Too Large`), `Expect: 100-continue`, CORS headers (`Authorization`, `x-api-key`, `anthropic-version`, `anthropic-beta`), and instant client-disconnect cancellation across queued sockets, prefill chunks, and decode.

</details>

---

## Project Layout

```text
extensa/
├── configure.py                 # Generates build.ninja (--models, --cuda-arch, --cuda-path, --static, --portable, --lto, --debug)
├── docs/                        # Architecture, roadmap & performance notes (ROADMAP.md, DEAD_ENDS.md, SM61_DP4A_REPORT.md)
├── tools/                       # Interleaved thermal-gated A/B/B/A benchmark judge (bench_ab.py)
├── include/extensa/ & src/
│   ├── core/                    # TigerStyle asserts, zero-dep JSON, safetensors, auto-config, 2 MiB THP/VRAM/mmap arenas, v3 page-deduped NVMe Radix Prefix Cache, io_uring/IOCP PLE
│   ├── ops/                     # Modular CUDA kernels (gemm.cu, gemv_{fp8_bf16,moe_nvfp4,q6,sm61}.cu), cpu_nvfp4 V2 + WaitPkg & Vulkan iGPU shaders
│   ├── tokenizer/               # Native tiktoken.model BPE + PCRE2-JIT pretokenizer + chat framing
│   ├── server/                  # Non-blocking OpenAI + Anthropic HTTP/SSE server, incremental streaming tool calling, forced tool_choice, JSON Schema PDA grammar, exact SSE stop filter, /metrics & idle-sleep
│   └── models/qwen4_moe/        # Modular engine (engine_{init,cache,decode,prefill}.cpp, ops_{hc_ple,gdn,qsa}.cu, dflash2, lora, vision, vision_npu.cpp) + inkling2_mini
└── tests/                       # Modular C++20/CUDA/Vulkan/NPU unit & parity suite (test_{core_server,qwen4_kernels,qwen4_phases,inkling2}.cpp, 127/127)
```

---

## Development History (Phases 1–21)

<details>
<summary><strong>Click to expand verified milestone log</strong></summary>

- **Phase 1 — Core, Tokenizer & Raw Loader:** 36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors loader, FP8 dense packing, NVFP4 expert arena, `io_uring O_DIRECT` PLE store.
- **Phase 2 — Exact Forward Pass & SSE Server:** ~35.5 tok/s baseline on RTX 5060 Laptop (8 GB), OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 — Blackwell Kernels, Dual-Bus MoE & INT8 KV:** 53–63 tok/s single-token decode via `sm_120a` `cvt.rn.f16x2.e2m1x2`, AVX-VNNI CPU miss tier, lossless INT8 KV + FP32 QSA sparse indexer, 110–158 tok/s prefill.
- **Phase 4 — DFlash2 Speculative Decoding:** Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter, batched Blackwell FP16 Tensor Core verify, register-resident GDN window.
- **Phase 5 — Production Server & Idle-Sleep:** `0 MiB` VRAM `--idle-sleep`, constant-time Bearer auth, `reasoning_effort` normalization, systemd integration.
- **Phase 6 — Kernel Fusion, DFlash2 CUDA Graph & Warm Cache:** 110–127 tok/s (`27.5–30.1 ms/r`), Four-over-Six NVFP4 DFlash2 in a single `cudaGraphExec_t`, Aging LRFU warm-cache profile, 12-core spin fix.
- **Phase 7 — Sector-Aligned `Q6_32`, Mixed HC Taps, ReplaySSM, Bias-12 VNNI & Streaming Prefill:** **163.1 tok/s mean** (`195` JSON/GSM8K, `164–184` Python, `137` C++20, `125–134` Prose @ `21.4–22.9 ms/r`), `2,982/10,240` expert slots, **`1,316 tok/s`** prefill up to 12K context.
- **Phase 8 — Elastic Demand-Paged KV, Host-Paged Cold Spill & Multi-Chat Snapshots:** Bit-exact (`0.00e+00` parity) 1,024-token demand-paged INT8 KV borrowing tail expert slots (`3,074/10,240` slots at 128K ctx), pinned host-RAM cold KV spill up to 128K+, and `1.5 GiB` LRU multi-chat prefix snapshots.
- **Phase 9 — Dynamic Draft Supplement, 16-Warp GPU Selector, O(1) Full-History N-gram, Criticality-Weighted LRFU & GPU Top-K Sampling:** **`172.7 tok/s` 5-workload mean at 128K context** (**213.0** JSON, **205.3** Python, **171.5** GSM8K, **139.5** Prose, **134.1** C++20), **118–128 tok/s** sampled chat (`T=0.7`) via 64-tile warp-bitonic GPU `topk_batch_f32` (`<= 4 KB` D2H), 64-tile `argmax_batch_f32`, 1-warp order-key router, BF16+F32 PLE `weight_scale`.
- **Phase 10 — 128K Radix Sparse Indexer, Zero-Barrier 4-Head Split-KV & 1,845 tok/s Streaming Prefill:** Multi-CTA tiled scoring + 4-pass 8-bit radix compaction (`3.65 ms/10L` at 128K, `2,047/2,047` bit-exact cells), zero-barrier 4-head register-shared Split-KV attention for QSA & DFlash2, dequant-once dense cuBLAS GEMMs, deduplicated batched PLE, `N=32` prefill grouped NVFP4 TC MoE, and 6-buffer cross-layer PCIe prefetch (`21.7 GB/s` effective, **`1,706–1,845 tok/s`** prefill at 8K–15.6K).
- **Phase 11 — Complete On-GPU Sampling, Exact HF RoPE Table, Batched Verify PLE & Official 8K Basalt Receipts:** On-GPU sequential-equivalent `apply_repetition_penalty_batch` (eliminating 8 MB logits D2H even with `rep_penalty != 1.0`), deterministic rollback-safe `Philox4x32-10` RNG (`--seed`), FP64-derived `__constant__` QSA RoPE `inv_freq` table, single-launch batched embed + Layer 1 PLE with inline verify snapshots, `--prompt-file` / `--prompt-ids-file`, **`108.7 tok/s` on exact 8K Basalt `code.ids`** (beating 16 GB 5060 Ti's `107.3 tok/s`), `33/33` unit tests PASS.
- **Phase 12 — RTX 5060 UX Hardening & Stages 1–6 Frontier Optimization:** Exact SSE stop-sequence filter, zero-swap-storm sequential shard wake, 40-layer GPU/CPU join profiler, GPU stochastic bilinear selector + Sun et al. Block Verification (`+13.5%` tok/s at `rep_penalty=1.12`), DFlash2 fused `Gate+Up+SwiGLU` / SWA Split-KV=2 (`1.72 ms/r`), 4-CTA GDN, QSA Split-KV=2, zero-loop fused `lm_head` argmax, VRAM reclamation (`+118` slots → `3,184/10,240` with `V=16`), O(log N) indexed binary min-heap + prompt-seeded warm-start (`+11.1%` cold-start 8K), 2 MiB THP + 8-group AVX2 CPU MoE + 1-CTA device `moe_plan`, O(1) Online Suffix Automaton (`V=16`, `198.8 tok/s` on verbatim code edits), and VRAM-resident QSA pooled index (`+24.8%` faster 51.6K spilled-KV prefill).
- **Phase 13 — Branching Tree Speculation, Radix Prefix Cache, JSON Schema Grammar, `/metrics` & Opt-In Vulkan iGPU MoE:** Dual-Branch Tree Speculation across GDN/PLE/QSA with Branch-B KV compaction, SGLang-style deduplicated Radix Prefix Cache (`shared_ptr` 1K KV pages, leaf-LRU eviction), compiled JSON / JSON-Schema PDA with `0.00 ms` forced-token speculation (OpenAI `response_format` + `--json-object`/`--json-schema`), `GET /metrics` telemetry, and runtime-loaded zero-copy Vulkan iGPU NVFP4 MoE co-processor (`EXTENSA_IGPU=1`); `52/52` unit tests PASS.
- **Phase 14 — On-Load LoRA, MXFP8 Shared Experts, Chunk-64 WY GDN, INT4 KV & Persistent NVMe Prefix Cache:** Zero-overhead on-load PEFT LoRA merging (`--lora`), Block-32 MXFP8 shared experts, Chunk-64 Schur-complement WY GDN prefill + 2D conv1d, Sign-Magnitude Group-32 INT4 KV (`--kv-mode int4`, 4 expert slots/1K page) + FP8-TC QSA indexer, and atomic NVMe disk persistence for the Radix Prefix Cache (`--prefix-cache-disk-mib`, **`90 ms` = `52,248 tok/s`** warm restore across restarts & `--idle-sleep`).
- **Phase 15 — Decode Kernel Floor, Blackwell PDL, Selective PCIe Miss-Splitting & Windows Hardening:** 15.2 KB SMEM 4-CTA/SM 6-split INT4 QSA decode (`1.73×`), FP8-TC indexer (`2.61×`), 40K+1K DFlash2 shortlist & Blackwell PDL, confidence-gated dynamic verify window + inclusive stochastic gate + zero-cliff partial 2 MiB THP slab pinning, selective multi-token decode PCIe miss-splitting (`cnt >= 4`) & promote-in-place (`decode_hit 68.7% → 78.0%`, `133–166 tok/s` interactive `T=0.7`), plus Windows native static `/MT` (`--static`), MSYS2 path normalization, and Intel Iris Xe Vulkan `requiredSubgroupSize = 32` fixes.
- **Phase 16 — Modular Split, Pascal `sm_61` dp4a Backend (PR #7) & 3,388 tok/s Cold 8K Prefill:** Split monolithic `gemv.cu`/`ops.cu`/`engine.cpp`/`test_phase1.cpp` into focused modules; integrated KGoldenboy's Pascal `sm_61` `__dp4a` & FP32-prefill backend (`src/ops/gemv_sm61.cu` + permanent CUDA 12.8 `pascal-sm61` Windows CI job); and cut cold 8K prefill from `4.61s (1,822 tok/s)` to **`2.29–2.55s (3,032–3,388 tok/s, +83%)`** via dynamic 16K mega-batch, Blackwell `cublasLt` FP8-E4M3 dense prefill, async overlapped PLE `io_uring`, **55.4 TFLOPS** `N=128/K=128` 2/3-stage `cp.async` W4A4 NVFP4 grouped MoE with PCIe-hiding wave ordering, 2Q/CTA exact sorted-union sparse QSA FP8-TC, and L2-fused HC/GDN (`0.018` dense / `0.0155` sparse KLD, `99/99` tests PASS).
- **Phase 17 (`v0.3.0` → `v0.4.0`) — 4,446 tok/s Cold 8.4K Prefill, FP16 Transposed GDN, `mmap` Prefetch & Zero-Flag Auto-Config:** Landed `v0.3.0` Zipf-split MoE + batched/cross-layer PCIe DMA, fused PLE+HC, bit-exact screened `Q6_32` `lm_head`, reuse-gated off-path LRFU swaps, online speculative draft-width cost model, zero-flag hardware auto-config (`--kv-mode` & `--prefix-cache-disk-mib`), and thermal-gated A/B/B/A judge (`tools/bench_ab.py`); followed in `v0.4.0` by **Phase 8A** batched `16×64` FP8-TC QSA indexer + 4Q dense & pipelined 2Q sparse attention (`-325.7 ms` QSA), **Phase 8B** 2-pass Chunk-32 Single-FP16 4-CTA WY V3 GDN + 1024-tok FP16 super-tile (`-115.9 ms` net), **Phase 9B** FP16 transposed GDN state with 16-lane `LDG.128`/`STG.128` decode (`1.35×–1.50×` GDN decode, `+17` VRAM slots → up to `3,225` slots, v2 disk prefix cache), `--expert-store mmap` `MADV_WILLNEED` decode/prefill prefetch (Issue #8, `+214.7%` cold-cache batched decode `14.73 → 40.64 tok/s`), and unified non-VNNI AVX2 Stage-57 SIMD layout parity (PR #9 by `@WillyTsai1006`) — cutting 8.4K cold prefill to **`1.89s` (`4,446 tok/s` mean, `4,455 tok/s` peak)** at **`0.0176` dense / `0.0197` sparse KLD** (`100%` top-5, `107/107` tests PASS, green Windows MSVC CI across `dynamic-md`, `static-mt`, and `pascal-sm61`).
- **Phase 18 (`v0.4.0` → `v0.5.0`) — Sub-1.8s 8.4K Prefill (`4,940 tok/s`), `cpu_nvfp4` V2 (`+13–17%` Decode), WaitPkg Low-Power Waits & Async Zero-VRAM Intel NPU Vision:** Merged PR #10 (`@WillyTsai1006`) + defense-in-depth Q6 bitplane registry lifecycle hardening (unregistering stale metadata on weight release, re-quantize, and `cuda_device_reset()`, verified bit-identical across 3-cycle `--idle-sleep` wakes with `EXTENSA_SCREENED_LMHEAD=1`); landed **Phase 12B** WaitPkg low-power waits (`EXTENSA_CPU_SPIN_MODE=auto`: `UMONITOR`/`UMWAIT C0.1` on CPU MoE workers + `TPAUSE C0.2` on CUDA sync), replacing busy-spin loops while improving decode throughput (`+4.4%`); shipped **Phase 12C (`cpu_nvfp4` V2, `EXTENSA_CPU_MOE_V2=1`)** with 16-wide F16C UE4M3 scale decode, unified zero-Port-5 interleaved VNNI/AVX2 kernels, P-core-weighted pipelined Stage 5→6 scheduling, and `ng32` Stage-6 specialization (`80 GB/s` on 14T, slashing `cpu_bubble` `-53%` to `-78%` and `miss_cpu` `-24%` to `-35%`, boosting greedy decode `+17.2%` interactive / `+13.2%` @ 8K and interactive `T=0.7` `+11.8%` to `137–166 tok/s`); added **Phase 12D** opt-in async zero-VRAM **Intel NPU Vision ViT** (`EXTENSA_NPU_VISION=1`, zero-build-dep `dlopen` `libopenvino_c.so`, disk-cached `.blob`s, `0.9985–0.9988` W8A16 / `0.9997–0.9999` FP16 cosine, `0 MiB` VRAM borrowed, `-87.3 ms` multimodal TTFT with `wait=0ms`); recorded Intel NPU 3720 MoE/DFlash2 limits in [DEAD_ENDS.md](docs/DEAD_ENDS.md) (#6); and pushed cold 8.4K prefill below 1.8s to **`1.70s` (`4,940 tok/s`, `~165×` vs `llama.cpp`)** at **`0.0204 <= 0.025`** combined decode KLD (`97.5%` top-1, `0.0176` dense KLD, **`110/110`** tests PASS, green Windows MSVC CI across `dynamic-md`, `static-mt`, and `pascal-sm61`).
- **Phase 19 (`v0.5.0` → `v0.6.0`) — Native 1M Elastic Context, Live NVMe Cold-KV Spill, 13.15× Parallel QSA Radix Top-K & O(N) Tokenizer:** Unlocked up to **1M (`1,048,576`) native context** on an 8 GB laptop GPU with **0 VRAM expert slots lost** (`3,194–3,225` slots identical at `--ctx 131072`, `524288`, and `1048576`) and **0% everyday regression** (`4,885–4,940 tok/s` cold 8.4K prefill in `1.70s`, `137–166 tok/s` interactive `T=0.7` decode); landed **Phase 13A** per-chunk KV page allocation, streaming v2 NVMe prefix cache (`2.77 GiB` 470K checkpoint restoring in **`1.96s` = `236.5K tok/s`**), strict post-reset RSS reclamation (`-1.83 GiB`), and live **NVMe cold-KV spill** (`EXTENSA_KV_NVME_SPILL`, `EXTENSA_KV_HOST_CAP_PAGES`, `EXTENSA_KV_SPILL_DIR`, `2.5 GiB` OS RAM floor, unwritten-page protection) — verified on **650K (`--ctx 1048576`) real NIAH** in `extensa serve` at **`2,031 tok/s`** prefill, **`1.22 GiB`** spilled / **`15.74 GiB`** demand-paged, **3/3 needles verbatim** (including Needle #1 on an NVMe-spilled page), `18.2 GiB` RSS (zero OOM, RAM-pinned experts untouched), and full `spill_fds=0` cleanup; eliminated O(N²) PCRE2 UTF-8 re-validation via linear O(N) RFC-3629 UTF-8 span scan + `PCRE2_NO_UTF_CHECK` + JIT (`960K`-token prompt tokenization `~12+ min` → **`0.31s`**, `>15,000×` faster); and shipped **Phase 13B** multi-CTA 11+11+10-bit parallel QSA radix top-k (`EXTENSA_QSA_RADIX_PAR`, **`8.5×` @ 256K / `11.0×` @ 512K / `13.15×` @ 1M** bit-exact speedup, untouched `<= 128K`, driving **470K real NIAH 3/3 verbatim** at **`2,497 tok/s`** prefill and **`155.9 tok/s`** decode), high-pos FP64 RoPE (`>= 256K` only, `< 4.8e-7` error), sub-tiled prefill `d_t_idx_scores` (`-114` borrowed slots @ 1M), and `kMaxGpuPenUnique = 65536` — achieving **`0.0171`** True Decode KLD (`n=1454`, `100%` top-5) with **`117/117`** unit & GPU/Vulkan/NPU parity tests PASS.
- **Phase 20 (`v0.6.0` → `v0.7.1`) — 5,659 tok/s Cold 8.4K Prefill (`1.49s`), +38 Hot VRAM Slots (`3,233`), Bit-Exact Decode Fusions, SAM-Skip DFlash2 & Lazy v3 Page-Deduped KV Cache:** Landed **Phase 14A** Blackwell NVFP4 `shared_expert` (`EXTENSA_SHARED_NVFP4`, `-55.5 MiB`) + Four-over-Six NVFP4 DFlash2 projections (`EXTENSA_DF2_NVFP4_ALL`, `-7.8 MiB`) adding **`+38` hot VRAM expert slots** (`3,195 → 3,233` identical at **both `128K` and `1M`** — `0` slots lost at `1M`!) while keeping GDN, QSA, HC, and `lm_head` strictly `Q6_32` (`QSA`/`HC` NVFP4 tested & locked OFF on KLD gate); shipped **Phase 14B** 2-term FP16-exact TC 2K SWA (`EXTENSA_DF2_FAST`, `3.17×` faster on 2K SWA, `-16%` 8.4K draft time), `0.00e+00` bit-exact per-layer decode fusions (`EXTENSA_DECODE_FUSE_V2`, `-113` launches/round), and prompt-vs-self-aware **SAM-skip DFlash2** (`EXTENSA_SAM_SKIP_DRAFT`), delivering **`324–342 tok/s`** byte-identical verbatim code edits (`+23.9%` vs 14B OFF), **`240 tok/s`** greedy JSON (`+7.2%`), **`+8.2%`** greedy prose, and **`+3.2%` greedy / `+2.8%` mean `T=0.7`** at 8.4K (`104–127 tok/s`) with zero short-prompt stochastic regression (`137–166 tok/s`); pushed **Phase 14C** cold 8.4K prefill (`EXTENSA_PREFILL_V2`) to **`5,659 tok/s` (`1.49s`, peak `5,675 tok/s`, `+14.9%` / `-221 ms` vs `v0.6.0`, `~189×` vs `llama.cpp`)** via persistent 8-worker pipelined `io_uring` PLE (`ple: 158.6 → 11.2 ms`, `ple_wait = 0.0 ms`), HC-V2 streaming-R + fused mix-quant + SwiGLU-FP8, and overlapped tail `restore`; and followed in **`v0.7.1`** with lazy write-back + v3 content-addressed `.kvpg` page-deduped NVMe prefix caching (`0 B` SSD writes during active chat, flushing leaf checkpoints on `--idle-sleep`, clean shutdown, or RAM eviction with `75.6 ms` warm restore and 100% `.kvpg` inode reuse) — holding hard lossless KLD `<= 0.025` (**`0.0213`** dense / **`0.0204`** sparse / **`0.0233`** decode, `99.9–100%` top-5) with **`127/127` `[PASS]`** tests and 0 warnings across `sm_120a`, `--portable` AVX2, `sm_75`, and all 3 Windows MSVC CI jobs.

- **Phase 21 (`v0.7.1` → `v0.7.2`) — Security & Agent Protocol Hardening, Cache Policy V2 (`+23.6%` 8.4K `T=0.7`), `+15` Bit-Exact VRAM Slots & Cross-GPU Unlocks:** Patched all 8 P0 crash/DoS/UAF bugs (PNG DEFLATE Kraft/bounds, 16-bit indexed PNG, image decompression bomb caps + single decode, JSON Schema `required` dedup + depth/node caps, `io_uring` CQE drain/fallback, `O(N log N)` min-heap BPE + PCRE2 limits, non-blocking HTTP accept + bounded I/O pool + total deadlines + pre-body auth + RFC 9112 smuggling rejects + default-off `--cors-origin`, and `ServeEngine` reset/sticky-CUDA 503 recovery), P1 SafeTensors/JSON/`flock`/OpenVINO/auth/metrics hardening, Anthropic `input_tokens` cached-token fix + `/v1/messages/count_tokens` + multimodal `tool_result`, OpenAI `/v1/responses`, `--asan`/`--ubsan`/`--tsan`, and Linux + Windows `--cpu-only` CI; shipped **`EXTENSA_STOCH_CALIB=1`/`EMA=1`** (`0.45f` reset/restore bugfix + 7-warp dual-stratum calibration), **`EXTENSA_DF2_FUSED_COMMIT=1`** (graph-fused `commit+draft`), bit-exact **`EXTENSA_VRAM_RECLAIM=1` + `EXTENSA_DF2_KV_INT8=1`** (`+15` lossless slots → `3,248` with DFlash2 / `3,273` standalone), and **`EXTENSA_CACHE_POLICY_V2=1`** (off-path heap/promo bookkeeping, GPU `Q8_16` D2H / FP16 H2D, sublinear LRFU + 4-round lock + persistent idle-DDR5 backlog, cutting `cpu_bubble` `7.72 → 0.85 ms/r` and lifting `T=0.7` 8.4K decode **`+23.60%`** and prefill `+2.34%`); plus 24–96 GB zero-sync `all_vram` device-plan, 15-line native Turing `sm_75` Tensor Cores + FP16 cuBLAS prefill, Ampere/Ada `shared_nvfp4` default, and 16 GB `--expert-store mmap` `MADV_DONTNEED` + `mincore` gating.

</details>

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments (`squid5060`, Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
