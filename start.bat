@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MiniMax Music 3 LoRA Trainer

rem Prefer CPython 3.11–3.13. Skip experimental 3.13t free-threading (no PyTorch wheels).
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

rem Default: project-local .venv
rem Optional: set MINIMAX_VENV_DIR=D:\venvs\MiniMax-Music3-LoRA to put the venv elsewhere
if defined MINIMAX_VENV_DIR (
  set "VENV_DIR=%MINIMAX_VENV_DIR%"
) else (
  set "VENV_DIR=%CD%\.venv"
)
set "PIP_CACHE_DIR=%VENV_DIR%\pip-cache"
set "TMP=%VENV_DIR%\tmp"
set "TEMP=%TMP%"
if not exist "%VENV_DIR%" mkdir "%VENV_DIR%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
if not exist "%TMP%" mkdir "%TMP%"

if exist "%VENV_DIR%\Scripts\python.exe" (
  "%VENV_DIR%\Scripts\python.exe" -c "import sys; raise SystemExit(0 if 'free-threading' not in sys.version else 1)" 2>nul
  if errorlevel 1 (
    echo Recreating venv: the previous one was Python 3.13t ^(no binary wheels^).
    rmdir /s /q "%VENV_DIR%" 2>nul
    mkdir "%VENV_DIR%"
  )
)

set "NEED_INSTALL="
if defined MINIMAX_REINSTALL set "NEED_INSTALL=1"
if not exist "%VENV_DIR%\Scripts\python.exe" set "NEED_INSTALL=1"
if not exist "%VENV_DIR%\.deps-ok" set "NEED_INSTALL=1"

if not exist "%VENV_DIR%\Scripts\python.exe" (
  echo Creating venv at %VENV_DIR% ...
  %PY_LAUNCHER% -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo Failed to create venv
    pause
    exit /b 1
  )
  set "NEED_INSTALL=1"
)

rem If venv lives outside the project, expose it as .venv via junction for tooling.
if /I not "%VENV_DIR%"=="%CD%\.venv" (
  if exist ".venv" (
    rmdir .venv 2>nul
    rmdir /s /q .venv 2>nul
  )
  if not exist ".venv" (
    mklink /J ".venv" "%VENV_DIR%" >nul
  )
)

call "%VENV_DIR%\Scripts\activate.bat"

if defined NEED_INSTALL (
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
  echo.>"%VENV_DIR%\.deps-ok"
) else (
  echo Using existing venv. Set MINIMAX_REINSTALL=1 to force pip again.
)

set "PYTHONPATH=%CD%"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "UI_PORT=8676"
if exist "config\settings.json" (
  for /f "usebackq delims=" %%p in (`python -c "import json,pathlib; p=pathlib.Path(r'config/settings.json'); print((json.loads(p.read_text(encoding='utf-8')).get('ui_port') or 8676) if p.exists() else 8676)"`) do set "UI_PORT=%%p"
)
echo.
echo Starting http://127.0.0.1:%UI_PORT%
start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:%UI_PORT%' -TimeoutSec 1 | Out-Null; Start-Process 'http://127.0.0.1:%UI_PORT%'; break } catch { Start-Sleep -Seconds 1 } }"
python -m server.app
pause
exit /b 0

:install_fail
echo.
echo pip install failed. The UI was not started.
pause
exit /b 1
