@echo off
REM Launch the benchmark on Windows.

setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m benchmark_lab run %*
