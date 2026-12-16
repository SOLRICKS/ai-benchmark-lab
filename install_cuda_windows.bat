@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup_windows.bat || exit /b 1
if "%~1"=="" (
  echo Usage: install_cuda_windows.bat cu130
  echo Select a supported CUDA wheel index for your driver and Python from https://pytorch.org/get-started/locally/
  exit /b 2
)
".venv\Scripts\python.exe" -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/%~1" || exit /b 1
".venv\Scripts\python.exe" -m benchmark_lab check
