@echo off
rem start-chat-auto.cmd - starts extensa (Qwen4-35B-A3B NVFP4 + DFlash2 drafter) on 127.0.0.1:8087 and the chat page
rem on 127.0.0.1:8088, then opens the page in the browser. Double-click it; no settings are needed.
rem
rem Works in two places:
rem   - the repo: tools\windows-chat\start-chat-auto.cmd runs <repo>\build\extensa.exe
rem   - the package made by make-package.cmd: runs the extensa.exe next to this file (CUDA DLLs included)
rem The engine picks the context length and the KV cache mode for the card itself (no --ctx / --kv-mode here).
rem A preflight (preflight.ps1) checks RAM, CPU, GPU, driver, DLLs and model files first and stops on a problem.
rem The engine then runs in this window: close the window (or press Ctrl+C) to stop it. chat_launcher.py serves
rem web\index.html, and nothing else, while the engine runs and stops serving it when the engine exits.
rem No API key: both servers listen on this PC only, and the engine accepts browser requests only from the chat page.
rem
rem Model files are looked for in this order:
rem   1. EXTENSA_MODEL_DIR / EXTENSA_DRAFTER_DIR, if set
rem   2. <root>\models\qwen4-35b-a3b-nvfp4 and <root>\models\qwen4-35b-a3b-dflash2  (root = repo or package folder)
rem   3. the Hugging Face cache (where "hf download" puts them without --local-dir; honours HF_HUB_CACHE / HF_HOME)
rem Optional settings (set them in the same window before running, e.g.  set IDLE=600):
rem   IDLE                 seconds idle before the engine frees VRAM and pinned RAM; it reloads in about a minute on
rem                        the next message (default 0 = never)
rem   EXTENSA_ARGS         extra engine flags, e.g.  --ctx 65536 --kv-mode int8
rem   EXTENSA_PORT         engine port (default 8087)
rem   CHAT_PORT            chat page port (default 8088)
rem   EXTENSA_NO_BROWSER=1 do not open the browser
rem   EXTENSA_SKIP_PREFLIGHT=1  start without the checks
rem timeout.exe is called by full path: Git for Windows ships GNU programs of the same names (timeout, find, sort)
rem that win when Git's usr\bin is on PATH.
setlocal EnableExtensions
set "HERE=%~dp0"
if exist "%HERE%extensa.exe" (
  for %%I in ("%HERE%.") do set "ROOT=%%~fI"
) else (
  for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
)
set "EXTENSA_EXE=%ROOT%\build\extensa.exe"
if exist "%HERE%extensa.exe" set "EXTENSA_EXE=%HERE%extensa.exe"
if not defined IDLE set IDLE=0
if not defined EXTENSA_PORT set EXTENSA_PORT=8087
if not defined CHAT_PORT set CHAT_PORT=8088

rem CUDA DLLs: Windows uses the ones next to extensa.exe first (package); otherwise the CUDA 12.9 install's bin folder.
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
if defined CUDA_PATH_V12_9 set "PATH=%CUDA_PATH_V12_9%\bin;%PATH%"

rem Model folders.
set "HFHUB=%USERPROFILE%\.cache\huggingface\hub"
if defined HF_HOME set "HFHUB=%HF_HOME%\hub"
if defined HF_HUB_CACHE set "HFHUB=%HF_HUB_CACHE%"
if not defined EXTENSA_MODEL_DIR call :find_model EXTENSA_MODEL_DIR qwen4-35b-a3b-nvfp4 RadixArk--Qwen4-35B-A3B-NVFP4
if not defined EXTENSA_DRAFTER_DIR call :find_model EXTENSA_DRAFTER_DIR qwen4-35b-a3b-dflash2 RadixArk--Qwen4-35B-A3B-Dflash2
rem A trailing backslash inside quotes would swallow the closing quote on the engine's command line.
if "%EXTENSA_MODEL_DIR:~-1%"=="\" set "EXTENSA_MODEL_DIR=%EXTENSA_MODEL_DIR:~0,-1%"
if "%EXTENSA_DRAFTER_DIR:~-1%"=="\" set "EXTENSA_DRAFTER_DIR=%EXTENSA_DRAFTER_DIR:~0,-1%"

rem Python 3 runs chat_launcher.py ("python" can be the Microsoft Store stub, so test it). The preflight gets its path.
set "EXTENSA_PYTHON="
for /f "delims=" %%P in ('python -c "import sys, http.server; print(sys.executable)" 2^>nul') do set "EXTENSA_PYTHON=%%P"
if defined EXTENSA_PYTHON if not exist "%EXTENSA_PYTHON%" set "EXTENSA_PYTHON="
if not defined EXTENSA_PYTHON for /f "delims=" %%P in ('py -3 -c "import sys, http.server; print(sys.executable)" 2^>nul') do set "EXTENSA_PYTHON=%%P"
if defined EXTENSA_PYTHON if not exist "%EXTENSA_PYTHON%" set "EXTENSA_PYTHON="

rem Engine already running? Then just open the page (exit code 2 = no engine running).
if not defined EXTENSA_PYTHON goto preflight
"%EXTENSA_PYTHON%" "%HERE%chat_launcher.py" --engine-port %EXTENSA_PORT% --page-port %CHAT_PORT% --open-if-running
if errorlevel 2 goto preflight
if errorlevel 1 goto stopped
exit /b 0

:preflight
if "%EXTENSA_SKIP_PREFLIGHT%"=="1" goto start_engine
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%HERE%preflight.ps1"
set PF=%ERRORLEVEL%
if "%PF%"=="0" goto start_engine
if "%PF%"=="3" (
  echo Starting anyway in 15 seconds. Press Ctrl+C to stop.
  "%SystemRoot%\System32\timeout.exe" /t 15 >nul
  goto start_engine
)
echo.
echo extensa was not started. Fix the FAIL lines above, then run this again.
pause
exit /b 1

:start_engine
if not defined EXTENSA_PYTHON (
  echo Python 3 was not found. Install it from python.org, tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
echo.
echo Engine:  %EXTENSA_EXE%
echo Model:   %EXTENSA_MODEL_DIR%
echo Drafter: %EXTENSA_DRAFTER_DIR%
title extensa engine (close this window to stop it)
"%EXTENSA_PYTHON%" "%HERE%chat_launcher.py" --engine-port %EXTENSA_PORT% --page-port %CHAT_PORT% --web "%HERE%web" -- "%EXTENSA_EXE%" serve "%EXTENSA_MODEL_DIR%" --dflash "%EXTENSA_DRAFTER_DIR%" --host 127.0.0.1 --port %EXTENSA_PORT% --idle-sleep %IDLE% --cors-origin http://127.0.0.1:%CHAT_PORT% --model-name extensa-qwen4 %EXTENSA_ARGS%
if errorlevel 1 goto stopped
exit /b 0

:stopped
echo.
echo extensa stopped with an error; the messages above say why.
pause
exit /b 1

rem :find_model VAR folder-name hf-cache-name  - sets VAR to the first folder that has a config.json.
:find_model
set "%1=%ROOT%\models\%2"
if exist "%ROOT%\models\%2\config.json" exit /b 0
for /d %%S in ("%HFHUB%\models--%3\snapshots\*") do if exist "%%S\config.json" set "%1=%%S"
exit /b 0
