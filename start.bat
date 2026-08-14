@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MiniMax Music 3 LoRA Trainer

rem Default "py -3" on this machine is 3.13t (free-threading). That ABI has no
rem PyTorch / safetensors wheels, so pip tries to build from source and needs Rust.
set "PY_LAUNCHER="
py -3.13 -c "import sys; raise SystemExit(0 if 'free-threading' not in sys.version else 1)" 2>nul
if not errorlevel 1 set "PY_LAUNCHER=py -3.13"
if not defined PY_LAUNCHER (
  py -3.12 -c "import sys" 2>nul
  if not errorlevel 1 set "PY_LAUNCHER=py -3.12"
)
if not defined PY_LAUNCHER (
  py -3.11 -c "import sys" 2>nul
  if not errorlevel 1 set "PY_LAUNCHER=py -3.11"
)
if not defined PY_LAUNCHER (
  echo.
  echo Need CPython 3.11, 3.12, or 3.13 — not the experimental 3.13t free-threading build.
  echo Install Python from https://www.python.org/downloads/ and uncheck "free-threaded".
  pause
  exit /b 1
)

echo Using %PY_LAUNCHER%
%PY_LAUNCHER% -c "import sys; print(sys.version)"

rem C: is often too full for a 2GB CUDA torch wheel. Keep the venv + pip cache on E:.
set "VENV_DIR=E:\MiniMax-Music3-LoRA-venv"
set "PIP_CACHE_DIR=%VENV_DIR%\pip-cache"
set "TMP=%VENV_DIR%\tmp"
set "TEMP=%TMP%"
if not exist "%VENV_DIR%" mkdir "%VENV_DIR%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
if not exist "%TMP%" mkdir "%TMP%"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if 'free-threading' not in sys.version else 1)" 2>nul
  if errorlevel 1 (
    echo Recreating venv: the previous one was Python 3.13t ^(no binary wheels^).
    rmdir /s /q .venv 2>nul
    rmdir /s /q "%VENV_DIR%" 2>nul
    mkdir "%VENV_DIR%"
  )
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
  echo Creating venv at %VENV_DIR% ...
  %PY_LAUNCHER% -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo Failed to create venv
    pause
    exit /b 1
  )
)

if exist ".venv" (
  rmdir .venv 2>nul
  rmdir /s /q .venv 2>nul
)
if not exist ".venv" (
  mklink /J ".venv" "%VENV_DIR%" >nul
)

call "%VENV_DIR%\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :install_fail

echo Installing CUDA PyTorch wheels...
python -m pip install --prefer-binary torch torchaudio --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 (
  echo cu130 index failed, trying PyPI torch...
  python -m pip install --prefer-binary torch torchaudio
  if errorlevel 1 goto :install_fail
)

echo Installing trainer packages...
python -m pip install --prefer-binary -r requirements.txt
if errorlevel 1 goto :install_fail

set PYTHONPATH=%CD%
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo.
echo Opening http://127.0.0.1:8676
start "" "http://127.0.0.1:8676"
python -m server.app
pause
exit /b 0

:install_fail
echo.
echo pip install failed. The UI was not started.
pause
exit /b 1
