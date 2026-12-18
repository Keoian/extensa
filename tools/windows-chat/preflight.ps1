# preflight.ps1 - checks that this PC can run extensa with Qwen4-35B-A3B NVFP4 + the DFlash2 drafter.
# start-chat-auto.cmd runs it before starting the engine. It prints PASS / WARN / FAIL / INFO per check.
# Exit code: 0 = all passed, 3 = passed with warnings, 1 = at least one FAIL (the launcher then stops).
# Inputs come from environment variables (set by start-chat-auto.cmd):
#   EXTENSA_EXE, EXTENSA_MODEL_DIR, EXTENSA_DRAFTER_DIR, EXTENSA_PYTHON (full path of python.exe, may be empty)
# Written for Windows PowerShell 5.1 (powershell.exe), which every Windows 10/11 PC has. ASCII only.

$ErrorActionPreference = 'Continue'
$script:fails = 0
$script:warns = 0

function Say([string]$tag, [string]$msg) {
    $color = @{ PASS = 'Green'; WARN = 'Yellow'; FAIL = 'Red'; INFO = 'Gray' }[$tag]
    Write-Host ('[' + $tag + '] ') -ForegroundColor $color -NoNewline
    Write-Host $msg
    if ($tag -eq 'FAIL') { $script:fails++ }
    if ($tag -eq 'WARN') { $script:warns++ }
}
function More([string]$msg) { Write-Host ('       ' + $msg) }
function GB([double]$bytes) { '{0:N1} GB' -f ($bytes / 1GB) }

# Length of a file, following symbolic links (the Hugging Face cache uses them when Windows allows it).
function Get-RealLength([string]$path) {
    try {
        $fs = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
        try { return $fs.Length } finally { $fs.Dispose() }
    } catch { return -1 }
}

$exe = $env:EXTENSA_EXE
$modelDir = $env:EXTENSA_MODEL_DIR
$drafterDir = $env:EXTENSA_DRAFTER_DIR
$python = $env:EXTENSA_PYTHON

Write-Host 'extensa preflight'
Write-Host ''

# --- 1. RAM -------------------------------------------------------------------------------------------------------
# The 16.9 GiB expert arena lives in RAM and is pinned for the GPU. The disk-backed fallback
# (--expert-store mmap) is Linux-only, so Windows needs 32 GB installed (about 31.7 GB shows as usable).
$cs = Get-CimInstance Win32_ComputerSystem
$os = Get-CimInstance Win32_OperatingSystem
$totalRam = [double]$cs.TotalPhysicalMemory
$freeRam = [double]$os.FreePhysicalMemory * 1KB
if ($totalRam -ge 30GB) {
    Say PASS ('RAM: ' + (GB $totalRam) + ' usable (32 GB needed)')
} else {
    Say FAIL ('RAM: ' + (GB $totalRam) + ' usable. extensa needs 32 GB: it keeps 16.9 GB of model experts in RAM,')
    More 'and on Windows there is no fallback that reads them from disk instead.'
}
# memory.cu PinnedArena pins min(16.9 GiB, free RAM - 2.5 GiB) at start; the rest stays pageable (slower).
if ($freeRam -lt 19.5GB) {
    Say INFO ('RAM free right now: ' + (GB $freeRam) + '. The engine pins up to 16.9 GB and leaves 2.5 GB for Windows;')
    More 'with less free at start it pins less and runs slower. Close large programs first for full speed.'
} else {
    Say INFO ('RAM free right now: ' + (GB $freeRam))
}

# --- 2. CPU: AVX2 -------------------------------------------------------------------------------------------------
# The Windows build uses /arch:AVX2 (configure.py) and never AVX-VNNI. IsProcessorFeaturePresent(40) =
# PF_AVX2_INSTRUCTIONS_AVAILABLE; 39 = PF_AVX_INSTRUCTIONS_AVAILABLE. Old Windows builds may not report either.
$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
if ($cpuName) { $cpuName = $cpuName.Trim() }
try {
    Add-Type -Namespace ExtensaPreflight -Name Native -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);
'@ -ErrorAction Stop
    $avx2 = [ExtensaPreflight.Native]::IsProcessorFeaturePresent(40)
    $avx = [ExtensaPreflight.Native]::IsProcessorFeaturePresent(39)
} catch { $avx2 = $false; $avx = $false }
if ($avx2) {
    Say PASS ('CPU: ' + $cpuName + ' (AVX2 present)')
} elseif ($avx) {
    Say FAIL ('CPU: ' + $cpuName + ' has no AVX2. extensa is built for AVX2 CPUs (Intel 2013+ / AMD Zen and newer).')
} else {
    Say WARN ('CPU: ' + $cpuName + ' - Windows did not report AVX/AVX2, so AVX2 could not be confirmed.')
    More 'Intel Core 4th gen (2013) or newer and every AMD Ryzen have AVX2; older CPUs cannot run extensa.'
}

# --- 3. NVIDIA GPU, compute capability, driver ----------------------------------------------------------------------
# Driver minimum for the CUDA 12.9 runtime (source: CUDA 12.9 Update 1 release notes,
# https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/ ):
#   Table 2, minimum driver for CUDA minor version compatibility, CUDA 12.x: Windows >= 528.33 (Linux >= 525.60.13).
#     Below this, the 12.x runtime cannot start at all.
#   Table 3, toolkit driver for CUDA 12.9 Update 1: Windows >= 576.57 (Linux >= 575.57.08).
# extensa.exe carries native sm_61 code only (configure.py: -gencode arch=compute_61,code=sm_61, no PTX), so it needs
# no PTX JIT and runs under minor version compatibility; NVIDIA still only guarantees every feature from 576.57.
$minDriver = [version]'528.33'
$toolkitDriver = [version]'576.57'
$smi = $null
$cmdSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($cmdSmi) { $smi = $cmdSmi.Source }
elseif (Test-Path -LiteralPath "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe") {
    $smi = "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
}
# CUDA arch of this extensa.exe: BUILD-INFO.txt (package) or build.ninja (repo build).
$buildArch = $null
if ($exe) {
    $exeDir = Split-Path -Parent $exe
    $info = Join-Path $exeDir 'BUILD-INFO.txt'
    $ninja = Join-Path (Split-Path -Parent $exeDir) 'build.ninja'
    foreach ($f in @($info, $ninja)) {
        if (-not $buildArch -and (Test-Path -LiteralPath $f)) {
            $m = Select-String -LiteralPath $f -Pattern '(?:code=sm_|cuda_arch=)([0-9]+)' | Select-Object -First 1
            if ($m) { $buildArch = [int]$m.Matches[0].Groups[1].Value }
        }
    }
}
if (-not $smi) {
    Say FAIL 'GPU: nvidia-smi not found, so no NVIDIA driver is installed. Install the current NVIDIA driver'
    More '(GeForce Game Ready or Studio) for your card, then run this again.'
} else {
    $rows = @(& $smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader,nounits 2>&1)
    $gpus = @()
    foreach ($r in $rows) {
        $p = ([string]$r).Split(',') | ForEach-Object { $_.Trim() }
        if (@($p).Count -ge 4) {
            try { $gpus += [pscustomobject]@{ Name = $p[0]; Cc = [version]$p[1]; Driver = [version]$p[2]; VramMiB = [int]$p[3] } } catch { }
        }
    }
    if ($gpus.Count -eq 0) {
        Say FAIL ('GPU: nvidia-smi could not report the card (' + (($rows | Select-Object -First 1) -join ' ') + ').')
        More 'This usually means the driver is very old or broken. Install the current NVIDIA driver.'
    } else {
        $best = $gpus | Sort-Object Cc -Descending | Select-Object -First 1
        $gpuOk = $false
        if ($best.Cc -lt [version]'6.1') {
            Say FAIL ('GPU: ' + $best.Name + ' has compute capability ' + $best.Cc + '. extensa needs 6.1 or newer (GTX 1050/1060/1070/1080 and later).')
        } elseif ($buildArch -and ($best.Cc.Major -ne [int][math]::Floor($buildArch / 10) -or ($best.Cc.Major * 10 + $best.Cc.Minor) -lt $buildArch)) {
            Say FAIL ('GPU: ' + $best.Name + ' (compute capability ' + $best.Cc + ') cannot run this extensa.exe: it holds sm_' + $buildArch + ' code only.')
            More ('Build it yourself with --cuda-arch=' + $best.Cc.Major + $best.Cc.Minor + ' (docs\WINDOWS_PASCAL.md).')
        } else {
            $gpuOk = $true
            Say PASS ('GPU: ' + $best.Name + ', compute capability ' + $best.Cc + ', ' + ('{0:N1}' -f ($best.VramMiB / 1024)) + ' GB VRAM')
        }
        if ($gpuOk -and $best.VramMiB -lt 7900) {
            Say WARN ('GPU memory: ' + ('{0:N1}' -f ($best.VramMiB / 1024)) + ' GB. extensa was tested on 8 GB and up; smaller cards are untested.')
        }
        if ($gpus.Count -gt 1) {
            Say INFO ('' + $gpus.Count + ' NVIDIA GPUs found. extensa uses CUDA device 0 (the fastest). To pick another, set')
            More 'CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<index shown by nvidia-smi>.'
        }
        $drv = $best.Driver
        if ($drv -lt $minDriver) {
            Say FAIL ('Driver: ' + $drv + ' is too old for the CUDA 12.9 runtime in extensa (needs ' + $minDriver + ' or newer,')
            More ('' + $toolkitDriver + ' or newer recommended). Install the current NVIDIA driver for your card.')
        } elseif ($drv -lt $toolkitDriver) {
            Say WARN ('Driver: ' + $drv + ' is older than ' + $toolkitDriver + ', the driver CUDA 12.9 Update 1 was released with.')
            More 'It should still work (CUDA 12 minor version compatibility), but update the driver if the engine fails to start.'
        } else {
            Say PASS ('Driver: ' + $drv + ' (CUDA 12.9 needs ' + $toolkitDriver + ' or newer)')
        }
    }
}

# --- 4. extensa.exe and the CUDA DLLs it imports -------------------------------------------------------------------
# dumpbin /dependents build\extensa.exe: cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll, WS2_32.dll, KERNEL32.dll
# (the C runtime is linked statically). Windows looks next to the exe first, then along PATH.
if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    Say FAIL ('extensa.exe not found at ' + $exe + '.')
    More 'Build it first (docs\WINDOWS_PASCAL.md, "Quick start for a new machine"), or use the ready-made package.'
} else {
    $dirs = @(Split-Path -Parent $exe) + @($env:PATH -split ';' | Where-Object { $_ -and $_.Trim() })
    $missingDll = @()
    $oldDll = @()
    $from = $null
    foreach ($dll in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
        $hit = $null
        foreach ($d in $dirs) {
            try { $c = Join-Path $d.Trim('"') $dll -ErrorAction Stop } catch { continue }
            if (Test-Path -LiteralPath $c -PathType Leaf -ErrorAction SilentlyContinue) { $hit = $c; break }
        }
        if (-not $hit) { $missingDll += $dll; continue }
        if (-not $from) { $from = Split-Path -Parent $hit }
        # cudart's file version ends in 12090 for CUDA 12.9 (cuBLAS uses another numbering, so check cudart only).
        if ($dll -eq 'cudart64_12.dll') {
            $vi = (Get-Item -LiteralPath $hit).VersionInfo
            if ($vi.FilePrivatePart -gt 0 -and $vi.FilePrivatePart -lt 12090) { $oldDll += ($hit + ' (CUDA ' + [math]::Floor($vi.FilePrivatePart / 1000) + '.' + [math]::Floor(($vi.FilePrivatePart % 1000) / 10) + ')') }
        }
    }
    if ($missingDll.Count -gt 0) {
        Say FAIL ('CUDA DLLs not found: ' + ($missingDll -join ', ') + '.')
        More 'Install the CUDA Toolkit 12.9 (it sets CUDA_PATH), or use the package, which has them next to extensa.exe.'
    } elseif ($oldDll.Count -gt 0) {
        Say WARN ('CUDA runtime older than 12.9 is found first: ' + ($oldDll -join ', '))
        More 'extensa was built with CUDA 12.9. Install CUDA 12.9 or copy its DLLs next to extensa.exe.'
    } else {
        Say PASS ('extensa.exe found; CUDA DLLs from ' + $from)
    }
}

# --- 5. Model and drafter folders ----------------------------------------------------------------------------------
# What the engine opens (src/ on branch local-1070):
#   model dir:   config.json (main.cpp detect_model_arch, models/qwen4_moe/config.cpp), tokenizer_config.json and
#                tiktoken.model (tokenizer/tiktoken_bpe.cpp), every *.safetensors file (core/safetensors.cpp
#                SafeTensorsArchive::open). The 19.1 GiB PLE table is not a separate file: it is 128 FP8 tensors
#                model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight inside the shards
#                (models/qwen4_moe/weights.cpp init_ple_store), read from disk while generating.
#   drafter dir: config.json with a dflash_config object and the *.safetensors file (models/qwen4_moe/dflash2.cpp).
$hfModel = 'hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models\qwen4-35b-a3b-nvfp4'
$hfDrafter = 'hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models\qwen4-35b-a3b-dflash2'

function Test-ModelDir([string]$dir) {
    $problems = @()
    if (-not $dir -or -not (Test-Path -LiteralPath $dir -PathType Container)) { return @('the folder does not exist') }
    foreach ($f in 'config.json', 'tokenizer_config.json', 'tiktoken.model') {
        if ((Get-RealLength (Join-Path $dir $f)) -le 0) { $problems += ('missing ' + $f) }
    }
    $cfg = Join-Path $dir 'config.json'
    if ((Get-RealLength $cfg) -gt 0) {
        $txt = [IO.File]::ReadAllText($cfg)
        if ($txt -notmatch '"model_type"\s*:\s*"(qwen4_moe|qwen4_moe_text|qwen3_5_moe)"' -and $txt -notmatch '"Qwen4') {
            $problems += 'config.json is not a Qwen4 MoE model (wrong folder?)'
        }
    }
    $index = Join-Path $dir 'model.safetensors.index.json'
    if ((Get-RealLength $index) -gt 0) {
        $raw = [IO.File]::ReadAllText($index)
        $shards = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($mm in [regex]::Matches($raw, ':\s*"([^"\\/]+\.safetensors)"')) { [void]$shards.Add($mm.Groups[1].Value) }
        $sum = [int64]0
        $missing = @()
        foreach ($s in $shards) {
            $len = Get-RealLength (Join-Path $dir $s)
            if ($len -le 0) { $missing += $s } else { $sum += $len }
        }
        if ($missing.Count -gt 0) {
            $problems += ('missing ' + $missing.Count + ' of ' + $shards.Count + ' weight files (' + (($missing | Sort-Object | Select-Object -First 3) -join ', ') + $(if ($missing.Count -gt 3) { ', ...' } else { '' }) + ')')
        } else {
            $tm = [regex]::Match($raw, '"total_size"\s*:\s*([0-9]+)')
            if ($tm.Success -and $sum -lt [int64]$tm.Groups[1].Value) {
                $problems += ('weight files are smaller than the index says (' + (GB $sum) + ' of ' + (GB ([double]$tm.Groups[1].Value)) + '): download incomplete')
            }
        }
        $ple = [regex]::Matches($raw, 'ngram_embedding\.shard_[0-9]+\.weight"').Count
        if ($ple -ne 128) { $problems += ('the index lists ' + $ple + ' of the 128 PLE table tensors (wrong model version?)') }
    } else {
        $st = @(Get-ChildItem -LiteralPath $dir -Filter '*.safetensors' -File -ErrorAction SilentlyContinue)
        if ($st.Count -eq 0) { $problems += 'no .safetensors weight files' }
        else { $problems += 'missing model.safetensors.index.json (cannot check that all weight files are there)' }
    }
    return $problems
}

function Test-DrafterDir([string]$dir) {
    $problems = @()
    if (-not $dir -or -not (Test-Path -LiteralPath $dir -PathType Container)) { return @('the folder does not exist') }
    $cfg = Join-Path $dir 'config.json'
    if ((Get-RealLength $cfg) -le 0) { $problems += 'missing config.json' }
    elseif ([IO.File]::ReadAllText($cfg) -notmatch '"dflash_config"') { $problems += 'config.json has no dflash_config (not the DFlash2 drafter?)' }
    $st = @(Get-ChildItem -LiteralPath $dir -Filter '*.safetensors' -File -ErrorAction SilentlyContinue | Where-Object { (Get-RealLength $_.FullName) -gt 0 })
    if ($st.Count -eq 0) { $problems += 'missing model.safetensors' }
    return $problems
}

$modelOk = $false
$p = @(Test-ModelDir $modelDir)
if ($p.Count -eq 0) {
    $modelOk = $true
    Say PASS ('Model: ' + $modelDir)
} else {
    Say FAIL ('Model folder ' + $modelDir + ': ' + ($p -join '; ') + '.')
    More 'Download it (about 44 GB; run again to resume an interrupted download), from the extensa folder:'
    More ('  ' + $hfModel)
    More 'or set EXTENSA_MODEL_DIR to the folder that holds it.'
}
$p = @(Test-DrafterDir $drafterDir)
if ($p.Count -eq 0) {
    Say PASS ('Drafter: ' + $drafterDir)
} else {
    Say FAIL ('Drafter folder ' + $drafterDir + ': ' + ($p -join '; ') + '.')
    More 'Download it (about 0.8 GB), from the extensa folder:'
    More ('  ' + $hfDrafter)
    More 'or set EXTENSA_DRAFTER_DIR to the folder that holds it.'
}

# --- 6. Disk ------------------------------------------------------------------------------------------------------
# The PLE table is read from the model drive on every token (an SSD is needed). The engine also writes a 2 GB prompt
# cache and long-context KV spill under %LOCALAPPDATA%\extensa (radix_prefix_cache.cpp, engine_init.cpp).
function Get-Drive([string]$path) {
    try { $full = [IO.Path]::GetFullPath($path); return New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($full)) } catch { return $null }
}
$modelDrive = $null
if ($modelDir) { $modelDrive = Get-Drive $modelDir }
if ($modelDrive -and $modelDrive.IsReady) {
    $free = [double]$modelDrive.AvailableFreeSpace
    $name = $modelDrive.Name.TrimEnd('\')
    if (-not $modelOk) {
        Say INFO ('Disk ' + $name + ' has ' + (GB $free) + ' free (the two downloads need about 45 GB).')
    } elseif ($free -lt 30GB) {
        Say WARN ('Disk ' + $name + ' (model drive): only ' + (GB $free) + ' free. Keep 30 GB free so Windows and extensa have room to work.')
    } else {
        Say PASS ('Disk ' + $name + ' (model drive): ' + (GB $free) + ' free')
    }
    try {
        $letter = $name.TrimEnd(':')
        $disk = Get-Partition -DriveLetter $letter -ErrorAction Stop | Get-Disk -ErrorAction Stop
        $pd = Get-PhysicalDisk -ErrorAction Stop | Where-Object { $_.DeviceId -eq [string]$disk.Number } | Select-Object -First 1
        if ($pd -and [string]$pd.MediaType -eq 'HDD') {
            Say WARN ('Disk ' + $name + ' is a hard disk. The 19 GB PLE table is read from disk for every token: put the model on an SSD.')
        }
    } catch { }
}
if ($env:LOCALAPPDATA -and $modelOk) {
    $cacheDrive = Get-Drive $env:LOCALAPPDATA
    if ($cacheDrive -and $cacheDrive.IsReady -and (-not $modelDrive -or $cacheDrive.Name -ne $modelDrive.Name)) {
        $free = [double]$cacheDrive.AvailableFreeSpace
        $name = $cacheDrive.Name.TrimEnd('\')
        if ($free -lt 16GB) {
            Say WARN ('Disk ' + $name + ': only ' + (GB $free) + ' free. extensa keeps its prompt cache in %LOCALAPPDATA%\extensa only when 16 GB are free.')
        } else {
            Say INFO ('Disk ' + $name + ' (%LOCALAPPDATA%, prompt cache): ' + (GB $free) + ' free')
        }
    }
}

# --- 7. Python (runs chat_launcher.py, which serves the chat page) -------------------------------------------------
if ($python) {
    $ver = (& $python --version 2>&1 | Select-Object -First 1)
    Say PASS ('Python for the chat page: ' + $ver)
} else {
    Say FAIL 'Python 3 not found. The launcher uses it to serve the chat page (chat_launcher.py).'
    More 'Install Python 3 from python.org and tick "Add python.exe to PATH", then run this again.'
}

# --- 8. "Lock pages in memory" (SeLockMemoryPrivilege) ------------------------------------------------------------
# Not needed. On Windows the expert arena is plain _aligned_malloc memory with 2 MiB alignment
# (include/extensa/core/win_compat.hpp aligned_alloc_bytes); advise_hugepage() is a no-op there, and nothing in
# src/ or include/ calls VirtualAlloc(MEM_LARGE_PAGES), AdjustTokenPrivileges or VirtualLock. Pinning is done by the
# NVIDIA driver through cudaHostRegister (src/core/memory.cu PinnedArena::reserve), which needs no user privilege.
$priv = & "$env:SystemRoot\System32\whoami.exe" /priv 2>$null | Select-String 'SeLockMemoryPrivilege'
if ($priv) {
    Say INFO '"Lock pages in memory" is granted to this user. extensa does not use it (it does not need it).'
} else {
    Say INFO '"Lock pages in memory" is not granted to this user. That is fine: extensa does not use Windows large'
    More 'pages; the NVIDIA driver pins its RAM (cudaHostRegister) without that privilege.'
}

Write-Host ''
if ($script:fails -gt 0) {
    Write-Host ('Preflight: ' + $script:fails + ' check(s) FAILED. Fix them, then run start-chat-auto.cmd again.') -ForegroundColor Red
    exit 1
}
if ($script:warns -gt 0) {
    Write-Host ('Preflight passed with ' + $script:warns + ' warning(s).') -ForegroundColor Yellow
    exit 3
}
Write-Host 'Preflight passed.' -ForegroundColor Green
exit 0
