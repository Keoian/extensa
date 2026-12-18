# extensa on Windows with a Pascal GPU (GTX 1070 / 1080 / 1080 Ti)

This branch (`local-1070`) runs extensa v0.7.3 with Qwen4-35B-A3B NVFP4 and the DFlash2 drafter on a
GTX 1070 8 GB (sm_61, no tensor cores), an i5-12400 and 32 GB of RAM under Windows 11. Every change
below was measured on that machine. The 1080 Ti (also sm_61) uses the same binary but has not been
tested yet.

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

## Build (Windows)

Needs Visual Studio 2022 Build Tools (MSVC; the VS 18 preview crashes `cudafe++`), CUDA 12.9.1, Python 3,
ninja, and vcpkg `pcre2:x64-windows-static`. From a VS 2022 x64 command prompt:

```
set CUDA_PATH=<path to CUDA 12.9.1>
set PATH=%CUDA_PATH%\bin;<ninja dir>;%PATH%
python configure.py --models=qwen4_moe --cuda-arch=61 --cuda-path "%CUDA_PATH%" --static --pcre2-dir <vcpkg>\installed\x64-windows-static
ninja
```

Keep `%CUDA_PATH%\bin` on PATH when running `build\extensa.exe`.

## Run

```
build\extensa.exe serve <models>\qwen4-35b-a3b-nvfp4 --dflash <models>\qwen4-35b-a3b-dflash2 ^
  --host 127.0.0.1 --port 8087 --ctx 262144 --kv-mode int8
```

- Pass `--kv-mode int8` explicitly. Without it, extensa picks lossy int4 KV on cards with 10 GiB or less
  when `--ctx` is 32768 or more.
- `--ctx 262144` keeps the whole KV cache on an 8 GB card (about 263K tokens fit in 60% of the expert
  slots at int8). Larger contexts spill to pinned RAM, then to disk, and get much slower.
- Needs 32 GB of RAM: the 16.9 GiB expert arena is pinned in RAM (the disk-backed fallback is Linux-only).
- CPU: AVX2 is required. The Windows (MSVC) build uses `/arch:AVX2` and the plain AVX2 CPU expert path
  (`__AVXVNNI__` is never defined), so the same binary runs on Intel 12th gen and AMD Zen 2/3 (e.g.
  Ryzen 5 5500). CPU threads and the CPU share of prompt reading are chosen automatically.

## Known issues

- Quality on sm_61: extensa's own KLD gate (dump-logits against `EXTENSA_DENSE_BF16=1`) measures KL 0.099
  against a 0.025 limit (top-1 agreement 92%). About 0.095 of it comes from the 6.25-bit dense weight
  format; a per-tensor-class bisect is in progress.
- Output is not bit-reproducible run to run, mainly because the GPU down-projection sums with atomicAdd.
- Not yet automatic: the largest context that fits the card (`--ctx`), and the int4 auto-selection above.
