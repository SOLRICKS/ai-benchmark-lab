@echo off
REM Install CUDA PyTorch on Windows.

setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "CUDA_BUILD=%~1"

if not defined CUDA_BUILD (
  echo Select a compatible PyTorch CUDA build:
  echo https://pytorch.org/get-started/locally/
  set /p "CUDA_BUILD=CUDA build: "
)

set CUDA_BUILD | findstr /r /x "CUDA_BUILD=cu[0-9][0-9]*" >nul || (
  echo Invalid CUDA build.
  exit /b 2
)

if not exist ".venv\Scripts\python.exe" call setup_windows.bat || exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/%CUDA_BUILD%" || exit /b 1
".venv\Scripts\python.exe" -m benchmark_lab check
