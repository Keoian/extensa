# Extensa for Windows: a 35B model on a GeForce GTX 10-series card

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![OS](https://img.shields.io/badge/Windows-10%20%2F%2011-0078d4)](docs/WINDOWS_PASCAL.md)
[![GPU](https://img.shields.io/badge/GPU-GTX%201070%20%2F%201080%20%2F%201080%20Ti%20(sm__61)-76b900)](docs/WINDOWS_PASCAL.md)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20NVFP4%20%2B%20DFlash2-8b5cf6)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

**Run Qwen4-35B-A3B, a 35-billion-parameter model, locally on an ordinary Windows PC with an older 8-11 GB GeForce
card and 32 GB of RAM.** Double-click one file, wait about a minute, and chat in your browser: no WSL, no Linux, no
flags to tune. On a GTX 1070 it reads prompts at 470-575 tokens/s, writes at 54-90 tokens/s, handles images and
holds up to 264K tokens of context. Follow-up questions about an image, and repeated prompts, answer in
under a second because their work is cached.

This is a fork of [extensa](https://github.com/dialectmaterial/extensa), a C++/CUDA engine built to fit this model
on 8 GB GPUs. Upstream targets Linux and RTX 50-series laptops. This fork makes it build, run and perform on
**Windows with Pascal GPUs** (GTX 1070, 1080, 1080 Ti), which have no tensor cores and a different memory model, and
adds a zero-configuration launcher. Every change was measured on a GTX 1070.

## What you get

- **A local chat page** at `http://127.0.0.1:8088`, opened automatically, with image upload.
- **An OpenAI- and Anthropic-compatible API** at `http://127.0.0.1:8087`, so other apps can use the model (see
  [Use it from other apps](#use-it-from-other-apps)).
- **Automatic settings for your card.** The engine picks the largest context that fits in VRAM and keeps the KV cache
  at lossless int8. Nothing to configure.
- **A preflight check** that tells you exactly what is missing (driver, RAM, model files, ...) instead of crashing.
- **Long context:** about 264K tokens on an 8 GB card and an estimated 420K on an 11 GB card.
- **Caching:** images already in the conversation are not encoded again, and a prompt that repeats an earlier one
  (a retry or regenerate) skips the work already done.
- **Images:** screenshots and photos, scaled to 1920x1080 at most; small text stays readable.

## Will it run on my PC?

| Part | Needed | Notes |
|---|---|---|
| OS | Windows 10 or 11, 64-bit | |
| GPU | GeForce GTX 1070, 1080 or 1080 Ti (8 GB+) | Other NVIDIA cards need their own build flag; see [docs](docs/WINDOWS_PASCAL.md) |
| Driver | NVIDIA 576.57 or newer | 528.33 is the hard minimum |
| RAM | 32 GB | 16.9 GiB of the model stays in RAM |
| CPU | Any with AVX2 (Intel 4th gen+, any Ryzen); 6 cores recommended | Examples: Core i5-12400, Ryzen 5 5500 |
| Disk | ~50 GB free on an SSD | Part of the model is read from disk for every token; a hard drive is too slow |

## How a 35B model fits in 8 GB

The model is a mixture of experts: 10,240 small expert networks, of which only 8 per layer (about 1B parameters)
work on each token, plus about 2.3B parameters used for every token. Extensa splits the work:

- **On the GPU:** the always-used weights, the attention cache (KV), and as many experts as fit (about 3,000 of
  10,240 on an 8 GB card). The engine keeps the most-used experts there and swaps hot ones in.
- **On the CPU, from RAM:** the remaining experts, computed in parallel with the GPU.
- **On the SSD:** a 19 GiB embedding table, read a few rows per token.
- **Longer context** takes VRAM from the expert cache: every 1,024 tokens of int8 KV cache uses the space of 7
  experts, up to 60% of them. That trade is what sets the maximum context and why writing slows somewhat at very
  long context.

## Install and run

Check [Will it run on my PC?](#will-it-run-on-my-pc) first.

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


## Use it from other apps

While it runs, the engine serves:

| Endpoint | For |
|---|---|
| `http://127.0.0.1:8087/v1` (`/v1/chat/completions`, `/v1/models`) | Any OpenAI-compatible client: Open WebUI, OpenCode, the OpenAI SDKs, `curl` |
| `http://127.0.0.1:8087` (`/v1/messages`) | Anthropic Messages clients and SDKs |
| `GET /metrics`, `GET /health` | Live stats (expert hit rate, draft acceptance) and a health check |

Streaming, tool calls, JSON schema output and `<think>` reasoning separation are supported. The full list is in the
[upstream README](docs/UPSTREAM_README.md#http-endpoints). The server listens on 127.0.0.1 only; it is not reachable
from other machines unless you change `--host`.

## Performance

Default start with no flags: int8 KV cache, DFlash2 drafter on, one user through the chat server. **Read** =
prompt processing (prefill), **write** = generation (decode), in tokens per second. Time to first token is
roughly prompt length / read speed. "Experts on GPU / on CPU": the model has 10,240 experts (40 layers x 256);
those that fit in VRAM run on the GPU, the rest run on the CPU from system RAM (see the notes below the tables).

### GTX 1070 8 GB: measured (reference system: Core i5-12400, 32 GB RAM)

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU | Basis |
|---|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **15.8 s** (11.7 s image encoding) | 84 | 2,990 (29%) / 71% | measured, 2 runs |
| Same image in a new chat | - | 4.0 s (image encoding reused) | 92 | 2,990 (29%) / 71% | measured, 2 runs |
| Follow-up question about the same image | - | **0.37 s** (cached) | 72 | 2,990 (29%) / 71% | measured, 3 runs |
| Second image added later in the chat | - | 14 s (only the new image is encoded) | 81 | 2,976 (29%) / 71% | measured, 3 runs |
| Same 16K prompt sent again (retry) | - | **0.06 s** (cached) | 65 | 2,892 (28%) / 72% | measured, 5 runs |
| 1K | 472 | 2.1 s | 85 (87 at T 0.7) | 2,997 (29%) / 71% | measured, 12+12 runs |
| 16K | 571 | 28 s | 77 (77 at T 0.7) | 2,892 (28%) / 72% | measured, 4+4 runs |
| 64K | 553 | 1.9 min | 73 (76 at T 0.7) | 2,570 (25%) / 75% | measured, 4+4 runs |
| 128K | 539 | 4.0 min | 63 (64 at T 0.7) | 2,129 (21%) / 79% | measured, 4+4 runs |
| 250K | 512 | 8.1 min | 54 (60 at T 0.7) | 1,296 (13%) / 87% | measured, 6+6 runs |
| **264K (max, picked automatically)** | 509 | 8.6 min | 55 (55 at T 0.7) | 1,205 (12%) / 88% | measured, 6+6 runs |

Medians of cold requests (no cached prefix) with 400-token answers (image answers stopped at 200-320 tokens);
needle recall was 3/3 in every long-context request. Model load takes about 23 s; VRAM peak was 7.8 GB of 8 GB.
The 16K-128K rows were measured with the machine otherwise idle. A web browser left open when the engine started
slowed that whole session by about 15%, so close one before benchmarking. With 4-6 runs, a write median can still move
about +/-5-8% by chance.
**Compared with the previous release's table:** writing is 25-41% faster (1K 68 -> 85, 64K 55 -> 73, 264K
39 -> 55 tok/s), reading is 2-15% faster (128K 510 -> 539, 250K 445 -> 512), and every changed kernel gives bit-identical results.
**SSD speed matters:** part of the model (per-layer embeddings) is read from the SSD for every prompt chunk, so a slow
or busy SSD lowers read speed. The engine uses about 19-22 GB of RAM (16.9 GB of it the expert copy); keep about
4 GB free for Windows and other programs. Write speeds are for chat-style
text. Code is more predictable and writes faster: 101 tok/s at 1K, 89 at 16K and 84 at 64K (greedy, 4 runs each).

The GTX 1080 and 1080 Ti tables below were scaled from the previous 1070 numbers and have not been updated for
the newer kernels. For a rough current estimate, multiply the 1070 table above by the factors listed under them.

### GTX 1080 8 GB: inferred from specs, not measured (assumes a 6-core AVX2 CPU and 32 GB RAM)

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU |
|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **~12-13 s** (9 s image encoding) | 50-54 | ~2,994 (29%) / 71% |
| Follow-up about the same image | - | <0.5 s (cached) | 50-54 | ~2,994 (29%) / 71% |
| 1.5K | 450-490 | ~3.3 s | 49-54 | ~2,994 (29%) / 71% |
| 5.5K | 530-570 | ~10 s | 46-50 | ~2,966 (29%) / 71% |
| 16K | 535-580 | ~29 s | 44-48 | ~2,896 (28%) / 72% |
| 64K | 500-540 | ~2.1 min | 41-44 | ~2,560 (25%) / 75% |
| 128K | 445-480 | ~4.6 min | 36-40 | ~2,126 (21%) / 79% |
| 250K | 350-380 | ~11.5 min | 34-42 | ~1,293 (13%) / 87% |
| **~264K (max, est.)** | 345-370 | ~12.3 min | 33-41 | ~1,209 (12%) / 88% |

### GTX 1080 Ti 11 GB: inferred from specs, read speed and max context checked against one user's run (assumes a 6-core AVX2 CPU and 32 GB RAM)

One user measured the previous build on a GTX 1080 Ti: **max context 418,816 tokens** (picked automatically),
**read 440-534 tok/s, write 34-86 tok/s** (the high end is predictable text), about 10.8 GB of VRAM in use.
Context sizes per number were not recorded. Read came in below the first spec-based estimate, so the read column
below was lowered to match (factor 1.2-1.3x over the previous 1070 numbers instead of 1.5-1.7x). On the same box,
stock llama.cpp (245,760 context, q4_0/q8_0 KV, all MoE layers on the CPU, ~6.8 GB VRAM) gave about 15 tok/s write
and 370 tok/s read; it was not tuned to use the remaining VRAM.

| Prompt | Read (tok/s) | Time to first token | Write (tok/s) | Experts on GPU / on CPU |
|---|---|---|---|---|
| 1920x1080 image + short question (~2K tokens) | - | **~10-11 s** (7-8 s image encoding) | 58-68 | ~4,814 (47%) / 53% |
| Follow-up about the same image | - | <0.5 s (cached) | 58-68 | ~4,814 (47%) / 53% |
| 1.5K | 435-470 | ~3.3 s | 58-67 | ~4,814 (47%) / 53% |
| 5.5K | 510-550 | ~10 s | 54-62 | ~4,786 (47%) / 53% |
| 16K | 515-560 | ~30 s | 53-61 | ~4,716 (46%) / 54% |
| 64K | 480-525 | ~2.2 min | 48-56 | ~4,380 (43%) / 57% |
| 128K | 430-465 | ~4.9 min | 43-50 | ~3,946 (39%) / 61% |
| 250K | 335-365 | ~12 min | 40-50 | ~3,113 (30%) / 70% |
| 384K | 270-295 | ~23 min | 36-45 | ~2,140 (21%) / 79% |
| **419K (max, measured)** | 265-285 | ~25 min | 35-44 | ~1,937 (19%) / 81% |

**How the other two cards were inferred** (all three are PCIe 3.0 x16):

| | GTX 1070 | GTX 1080 | GTX 1080 Ti |
|---|---|---|---|
| FP32 compute (int8 dp4a is 4x) | 6.5 TFLOPS | 8.9 TFLOPS (1.37x) | 11.3 TFLOPS (1.75x) |
| Memory bandwidth | 256 GB/s | 320 GB/s (1.25x) | 484 GB/s (1.89x) |
| VRAM / expert slots | 8 GB / 3,011 (measured) | 8 GB / ~3,008 | 11 GB / ~4,830 |
| Max context (int8 KV in VRAM) | 264K (measured) | ~264K | 419K (measured by a user) |
| Read and image-encoding factor | 1x | 1.25-1.35x (likely lower, see the 1080 Ti note) | read 1.2-1.3x (measured by a user); image 1.5-1.7x (est.) |
| Write factor | 1x | 1.1-1.2x | 1.3-1.5x |

- Read and image encoding are compute-bound on the 1070 (GPU 90-100% busy), so they scale with compute, minus
  fixed costs such as the disk reads of the embedding table.
- About 17% of each write step is CPU and driver overhead that does not get faster with the GPU; the rest is
  memory-bandwidth-bound GPU work.
- The engine prints the real slot count and context at startup. Expect less if the card also drives large or
  multiple monitors. Factory clocks vary by card model (about +/-10%). Rows above 264K are the least certain.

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
cap keeps image time near 16 s. Small text survives: a 1080p screenshot of a system monitor was read correctly.
Set `EXTENSA_IMAGE_MAX_PIXELS=<pixels>` before starting to change the cap (`0` = only the model's own limit). An
image deep into a long conversation is not measured; image encoding borrows expert slots for its workspace.
Each image's encoding is cached in RAM, so asking about it again costs almost nothing, and the same image in a
new chat takes about 5 s instead of 16 s.

**Run to run:** write speed varies about +/-15% between identical runs (how many drafted tokens are accepted), and
output is not bit-reproducible (the expert cache and the drafted-token window depend on timing). Predictable text such as code usually writes faster (not measured here).


## What this fork changes

All changes are measured on the GTX 1070; the full list with file names is in
[docs/WINDOWS_PASCAL.md](docs/WINDOWS_PASCAL.md). Ideas that were measured on this card and did not help are in
[docs/DEAD_ENDS.md](docs/DEAD_ENDS.md) (entries 29-38).

- **Builds and runs on Windows with MSVC** (stack size, CUDA graph guards, static runtime).
- **Long prompts work under Windows' pinned-memory limit:** fixed a crash on prompts over 4K tokens, and pinned RAM
  is now shared dynamically between experts and the KV cache, so contexts past 64K no longer fail.
- **Faster long context:** the KV cache may use up to 60% of the expert cache (was 10%): 128K prompts read 37%
  faster and write 15% faster.
- **Faster speculative decoding:** calibrated window-size tables for greedy text and an exact stop rule for
  sampled text decide how many drafted tokens to check per step: writing +2-6%.
- **Faster Pascal kernels**, all with bit-identical output: the attention, expert, router and output kernels used
  to check drafted tokens and to read prompts were reworked for the GTX 10-series. Writing is 20-29% faster at
  1K-64K and 11-13% faster at 128K; prompt reading is 21-32% faster at 16K-128K and 60-70% faster at 250K and the maximum context
  (time to first token at 264K: 16 min down to 9.5 min).
- **Faster SSD reads on Windows:** prompt processing reads the per-layer embeddings on 4 threads and fetches the
  next chunk's rows while the current chunk runs (+3-17% read speed); the model loads with direct reads that skip
  Windows' file cache, so loading takes about 24 s instead of 44 s and no longer pushes other programs out of RAM.
- **Faster writing, bit-identical output:** the per-layer embedding rows for each step are fetched while the
  drafter runs, small copies go through a copy kernel, the attention, indexer, router and norm kernels used to check
  drafted tokens were reworked for sm_61, and the DFlash2 drafter's own kernels were rewritten (its pass went from
  4.05 to about 2.5 ms per step), and host work between drafting and checking was cut in half. Writing is
  25-41% faster than the previous release (1K 68 -> 85 tok/s, 64K 55 -> 73, 264K 39 -> 55).
- **Faster long-context writing:** CPU experts run asynchronously and signal the GPU when done, the fused MoE
  combine kernel now runs (an initializer bug had disabled it), the drafter's prompt index is built during prompt
  reading instead of stalling the first step (0.8 s at 264K), and from 96K context expert copies into VRAM are
  spread across the layers instead of queuing behind other transfers.
- **Better choice of how many drafted tokens to check (greedy):** a small model fitted on traced runs predicts
  which drafted tokens will be accepted, using the drafter's confidence and its spread. Writing is about 1-1.5%
  faster in live tests at 1K-128K, with no slowdown found up to 264K; greedy verification stays exact. `EXTENSA_SPEC_ACC=0`
  restores the previous rule.
- **Repeatable expert sums:** the GPU expert kernels added each token's expert outputs with floating-point atomics,
  so the order, and the last bits, changed from run to run; they now use an order-independent fixed-point sum with no
  measured speed cost. `EXTENSA_MOE_DET=0` restores the old kernels.
- **Fewer kernel launches when checking drafted tokens:** most of each layer's work before routing is replayed as a
  recorded CUDA graph instead of about 30 separate launches, which cost extra on the GPU under Windows. Each check step
  is 1-4% faster from 1K to 250K, with identical output. Each layer's tail after the experts is a graph too.
  `EXTENSA_LAYER_GRAPH=0` and `EXTENSA_TAIL_GRAPH=0` turn them off.
- **Optional RAM lock:** `EXTENSA_LOCK_TAIL=1` keeps the 2.1 GB of the expert copy that is not pinned from being
  paged out. Off by default: with at least 1 GB of RAM free, Windows did not page it out in testing.
- **Optional expert skipping for very long prompts (lossy):** `EXTENSA_MOE_SKIP=fast` skips low-weight experts that
  would run on the CPU. Writing was about 5-6% faster at 250K and 264K, with no clear gain below that; perplexity
  rises 0.6% (`light`: 1.3%). Off by default.
- **Steadier CPU expert threads:** when Windows pauses one worker thread, the others take over its share instead
  of waiting.
- **Zero-config start:** `--ctx auto` and int8-first KV; int4 (lossy) only when you ask for more context than fits.
- **Images capped at 1080p** so a 4K image no longer runs out of VRAM.
- **Windows launcher, preflight, chat page and a packaging script** for PCs without the build tools.
- **Includes upstream's December 2026 changes** (merged and re-measured on the 1070): image and prompt caching,
  speculative-decoding fixes for sampling, and a fix for an FP16 rounding bug in the Windows CPU expert path.
  Upstream's new tensor-core kernels need newer GPUs and stay off on Pascal. From 64K to 264K, prompt reading is
  unchanged and writing stays within about 6% of the previous release, with all needle-recall checks passing.
- **The full test suite passes on sm_61** (174 tests).

## Known limitations

- **Quality vs the reference weights:** on Pascal the always-used weights are stored at 6.25 bits (newer GPUs use
  other formats). Measured the way upstream measures it (code and chat prompts, 129 scored tokens), KL against
  full-precision weights is 0.024, the same as upstream's 0.018-0.023. Long prose scores higher (0.095 on our
  3,795-token test; top-1 agreement 92%). Almost all of it comes from tiny weight differences flipping which experts
  a token is routed to, which happens with any small perturbation. Needle recall and answer checks pass.
- **Speed varies about +/-15% between identical runs**, and output is not bit-reproducible.
- **Python 3 is required** for the launcher and chat page (the engine itself has no Python).
- **The GTX 1080 and 1080 Ti numbers are estimates**; only the GTX 1070 has been measured.

## Upstream

Extensa is by [dialectmaterial](https://github.com/dialectmaterial/extensa). Upstream's README (Linux, RTX 5060,
CLI reference, design notes) is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md). Linux builds and
newer GPUs are better served by upstream directly.

## License and acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for acknowledgments (`squid5060`,
Basalt/Strata, FlashInfer/NVIDIA Model Optimizer, Google Research TurboQuant, and RadixArk/Qwen).
