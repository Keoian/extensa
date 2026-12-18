@echo off
rem make-package.cmd - packs build\extensa.exe, the CUDA DLLs it imports, the chat launcher and a README into
rem build\package\extensa-windows\ and zips that folder to build\package\extensa-windows.zip.
rem The zip runs on a Windows PC without the CUDA Toolkit (it still needs the NVIDIA driver, Python 3 and the model).
rem Nothing is uploaded anywhere.
rem
rem Run it after ninja, from the "x64 Native Tools Command Prompt for VS 2022" (it needs dumpbin).
rem The output goes to build\package, which git ignores (build/ in .gitignore):
rem   tools\windows-chat\make-package.cmd
rem The CUDA DLLs are taken from the CUDA used for the build (the nvcc path in build.ninja), else CUDA_PATH_V12_9
rem or CUDA_PATH. For the GTX 10-series build (CUDA 12.9.1) dumpbin /dependents build\extensa.exe lists
rem cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll, WS2_32.dll and KERNEL32.dll (the C runtime is static),
rem and cublas64_12.dll itself imports cublasLt64_12.dll: about 770 MB of DLLs, most of it cublasLt.
setlocal EnableExtensions
set "HERE=%~dp0"
for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
set "EXE=%ROOT%\build\extensa.exe"
set "OUT=%ROOT%\build\package"
set "PKG=%OUT%\extensa-windows"
set "ZIP=%OUT%\extensa-windows.zip"

if not exist "%EXE%" goto no_exe
where dumpbin >nul 2>&1 || goto no_dumpbin

rem CUDA bin folder: the one whose nvcc built extensa.exe.
set "CUDABIN="
if exist "%ROOT%\build.ninja" for /f "tokens=1,* delims== " %%A in ('findstr /b /c:"nvcc = " "%ROOT%\build.ninja"') do set "NVCC=%%B"
if defined NVCC set "NVCC=%NVCC:"=%"
if defined NVCC for %%I in ("%NVCC%") do set "CUDABIN=%%~dpI"
if defined CUDABIN if not exist "%CUDABIN%cudart64_12.dll" set "CUDABIN="
if not defined CUDABIN if defined CUDA_PATH_V12_9 set "CUDABIN=%CUDA_PATH_V12_9%\bin\"
if not defined CUDABIN if defined CUDA_PATH set "CUDABIN=%CUDA_PATH%\bin\"
if not defined CUDABIN goto no_cuda
if not exist "%CUDABIN%cudart64_12.dll" goto no_cuda

echo Packaging %EXE%
echo CUDA DLLs from %CUDABIN%
if exist "%PKG%" rmdir /s /q "%PKG%"
if exist "%ZIP%" del /q "%ZIP%"
mkdir "%PKG%" || goto fail

echo.
echo dumpbin /dependents build\extensa.exe:
dumpbin /nologo /dependents "%EXE%" > "%OUT%\dependents.txt" || goto fail
type "%OUT%\dependents.txt"
copy /y "%EXE%" "%PKG%\" >nul || goto fail
call :deps "%EXE%" || goto fail

rem Launcher, chat page (web\ holds index.html only: it is the one folder the page server reads), README, licences.
for %%F in (start-chat-auto.cmd preflight.ps1 chat_launcher.py README.txt) do copy /y "%HERE%%%F" "%PKG%\" >nul || goto fail
mkdir "%PKG%\web" || goto fail
copy /y "%HERE%web\index.html" "%PKG%\web\" >nul || goto fail
for %%F in (LICENSE NOTICE) do if exist "%ROOT%\%%F" copy /y "%ROOT%\%%F" "%PKG%\%%F.txt" >nul
if exist "%CUDABIN%..\EULA.txt" (copy /y "%CUDABIN%..\EULA.txt" "%PKG%\CUDA-EULA.txt" >nul) else if exist "%CUDABIN%..\LICENSE" copy /y "%CUDABIN%..\LICENSE" "%PKG%\CUDA-EULA.txt" >nul

rem BUILD-INFO.txt: source commit, CUDA arch (preflight.ps1 reads cuda_arch to check the GPU) and imported DLLs.
rem commit= is "git describe --always --dirty": it ends in -dirty when the tree had uncommitted changes, so the
rem package does not claim to be that commit. "unknown" without git. No local paths go into the package.
set "COMMIT=unknown"
where git >nul 2>&1 && for /f "delims=" %%C in ('git -C "%ROOT%" describe --always --dirty 2^>nul') do set "COMMIT=%%C"
> "%PKG%\BUILD-INFO.txt" echo commit=%COMMIT%
powershell.exe -NoProfile -Command "$m = Select-String -LiteralPath '%ROOT%\build.ninja' -Pattern 'code=sm_([0-9]+)' -ErrorAction SilentlyContinue | Select-Object -First 1; if ($m) { 'cuda_arch=' + $m.Matches[0].Groups[1].Value }" >> "%PKG%\BUILD-INFO.txt"
>> "%PKG%\BUILD-INFO.txt" echo extensa.exe imports (dumpbin /dependents):
findstr /r /i /c:"^ *[^ ]*\.dll$" "%OUT%\dependents.txt" >> "%PKG%\BUILD-INFO.txt"

echo.
echo Zipping...
if exist "%SystemRoot%\System32\tar.exe" (
  "%SystemRoot%\System32\tar.exe" -a -c -f "%ZIP%" -C "%OUT%" extensa-windows || goto fail
) else (
  powershell.exe -NoProfile -Command "Compress-Archive -Path '%PKG%' -DestinationPath '%ZIP%' -Force" || goto fail
)
echo.
dir "%PKG%"
echo Done: %ZIP%
exit /b 0

rem :deps FILE - copy every DLL that FILE imports and that exists in CUDABIN, then the DLLs those import.
:deps
for /f "tokens=1" %%D in ('dumpbin /nologo /dependents "%~1" ^| findstr /r /i /c:"^ *[^ ]*\.dll$"') do (
  if exist "%CUDABIN%%%D" if not exist "%PKG%\%%D" (
    echo   copying %%D
    copy /y "%CUDABIN%%%D" "%PKG%\" >nul || exit /b 1
    call :deps "%PKG%\%%D" || exit /b 1
  )
)
exit /b 0

:no_exe
echo build\extensa.exe not found. Build it first: see docs\WINDOWS_PASCAL.md, "Quick start for a new machine".
exit /b 1
:no_dumpbin
echo dumpbin not found. Run this from the "x64 Native Tools Command Prompt for VS 2022".
exit /b 1
:no_cuda
echo Could not find the CUDA 12.9 bin folder with cudart64_12.dll. Set CUDA_PATH to your CUDA 12.9 install.
exit /b 1
:fail
echo Packaging failed.
exit /b 1
