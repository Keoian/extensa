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
| PLE row reads: batches of >= 512 reads go over 4 reader threads, each keeping 64 reads in flight (`EXTENSA_IO_LANES=0` restores one thread with 128-read barriers) | `src/core/io_uring_store.cpp/.hpp` | 16K chunk PLE fetch 2.0-2.6 s -> 1.45-1.7 s (8-9 s -> under 3 s when the SSD is slow) |
| Chunked prefill fetches the next chunk's PLE rows while the current chunk runs (`EXTENSA_PLE_PREFETCH_NEXT=0` turns it off) | `engine_prefill.cpp`, `engine.hpp`, `engine_init.cpp` | Prompt reading, with the row above: 16K 516 -> 538, 64K 458 -> 537, 128K 503 -> 534 tok/s; output unchanged |
| Model load reads the shards with unbuffered 4 MiB reads instead of copying from a file mapping (`EXTENSA_LOAD_DIRECT=0` or `--buffered-ple` restores the mapping) | `weights.cpp` | Expert load median 44 -> 24 s; no 17 GiB of file cache that pushes other programs to the page file |
| Opt-in `EXTENSA_LOCK_TAIL=1`: VirtualLock the pageable part of the expert arena (the ~2.1 GiB that is not pinned) after raising the minimum working set; skipped above `EXTENSA_LOCK_TAIL_MAX_MIB` (4096). Diagnostics: `EXTENSA_TAIL_TRACE=<file>` (tail residency), `EXTENSA_WS_WATCH=1` (faults by address), eviction / tail / page-fault fields in `EXTENSA_ROUND_TRACE` | `memory.cu/.hpp`, `weights.cpp`, `engine_decode.cpp`, `engine_cache.cpp` | Off by default. While at least ~1 GiB of RAM is available Windows does not trim the tail (0 faults). With the working set emptied every 3 s, decode steps are 17% slower unlocked and 8% slower locked |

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
- Output is not bit-reproducible run to run, mainly because the GPU down-projection sums with atomicAdd.
- int4 KV is lossy. The auto-pick uses it only when the `--ctx` you ask for does not fit at int8, and it
  prints a warning when it does. Pass `--kv-mode int8` to keep int8 at any context.
- The launcher and the chat page server are a Python script (`chat_launcher.py`), so Python 3 must be installed.
