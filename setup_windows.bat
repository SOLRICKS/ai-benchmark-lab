@echo off
REM Create the Windows virtual environment.

setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -e ".[test]" || exit /b 1
".venv\Scripts\python.exe" -m pytest -q || exit /b 1
".venv\Scripts\python.exe" -m benchmark_lab --help
