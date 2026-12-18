extensa for Windows: Qwen4-35B-A3B chat on a GTX 10-series (Pascal) card
=========================================================================

What the PC needs
- Windows 10 or 11, 64-bit
- NVIDIA GTX 1070 / 1080 / 1080 Ti (compute capability 6.1, 8 GB or more). This build holds sm_61 code only
  (see BUILD-INFO.txt); other cards need their own build (docs\WINDOWS_PASCAL.md in the source).
- NVIDIA driver 576.57 or newer
- 32 GB RAM and a CPU with AVX2 (Intel Core 4th gen or newer, any AMD Ryzen)
- About 50 GB free on an SSD for the model
- Python 3 from python.org (tick "Add python.exe to PATH"). It runs the launcher, serves the chat page and
  provides "hf".
The CUDA Toolkit is not needed: the CUDA DLLs are in this folder.

If Windows blocks the files: right-click the zip, Properties, tick "Unblock", OK, then extract.

Download the model (once, about 45 GB)
  pip install -U huggingface_hub
  cd <this folder>
  hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models\qwen4-35b-a3b-nvfp4
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models\qwen4-35b-a3b-dflash2
An interrupted download resumes when you run the same command again.
Already have it elsewhere? Set EXTENSA_MODEL_DIR and EXTENSA_DRAFTER_DIR to those folders. A plain
"hf download RadixArk/..." (no --local-dir, into the Hugging Face cache) is found automatically too.

Start
  Double-click start-chat-auto.cmd.
It checks the PC first (PASS / WARN / FAIL lines) and stops with an explanation if something is missing. Then the
engine runs in that window (close the window, or press Ctrl+C, to stop it), the chat page is served and
http://127.0.0.1:8088/ opens in the browser. Loading takes about a minute; the page shows "Ready" when it can answer.
The page server sends web\index.html and nothing else, and it stops when the engine stops.
Both servers listen on this PC only (127.0.0.1). There is no API key and nothing leaves the PC.

Settings: none needed. The engine picks the context length and the KV cache mode that fit the card.
Optional, typed in a cmd window before running start-chat-auto.cmd from that window:
  set IDLE=600                     free VRAM and pinned RAM after 10 idle minutes (reloads in about a minute)
  set EXTENSA_ARGS=--ctx 65536     fixed context length (add --kv-mode int8 to force 8-bit KV)
  set EXTENSA_MODEL_DIR=D:\models\qwen4-35b-a3b-nvfp4      (example path)
  set EXTENSA_PORT=8097            engine port (default 8087)
  set CHAT_PORT=8098               chat page port (default 8088)
  set EXTENSA_SKIP_PREFLIGHT=1     skip the checks

Files
  extensa.exe                 the engine (branch local-1070)
  cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll
                              NVIDIA CUDA 12.9 runtime and cuBLAS, redistributed under CUDA-EULA.txt
  start-chat-auto.cmd         launcher
  preflight.ps1               the PC check the launcher runs
  chat_launcher.py            runs the engine in the launcher window and serves the chat page while it runs
  web\index.html              the chat page (the only file the page server sends)
  BUILD-INFO.txt              source commit (ending in -dirty if built from uncommitted changes), CUDA arch,
                              the DLLs extensa.exe imports
  LICENSE.txt, NOTICE.txt     extensa's licence

In the source tree (tools\windows-chat\) the same launcher runs ..\..\build\extensa.exe, uses the CUDA DLLs of the
CUDA 12.9 install (CUDA_PATH), and looks for the model in <repo>\models\. make-package.cmd builds this package.
