@echo off
setlocal
cd /d "%~dp0"

set "RUNTIME=%~dp0_runtime"
set "VENV=%RUNTIME%\venv"
set "HF_HOME=%RUNTIME%\models\huggingface"
set "HUGGINGFACE_HUB_CACHE=%RUNTIME%\models\huggingface\hub"
set "TORCH_HOME=%RUNTIME%\models\torch"
set "PIP_CACHE_DIR=%RUNTIME%\pip_cache"

echo ============================================================
echo  Subgen Portable Setup (Single-Folder Disposable Runtime)
echo ============================================================
echo  All packages, models, and caches will be installed inside:
echo    %RUNTIME%
echo  Nothing is saved to C:\Users\...\AppData or .cache.
echo ============================================================
echo.

if not exist "%RUNTIME%" mkdir "%RUNTIME%"
if not exist "%RUNTIME%\models\huggingface\hub" mkdir "%RUNTIME%\models\huggingface\hub"
if not exist "%RUNTIME%\models\torch" mkdir "%RUNTIME%\models\torch"
if not exist "%RUNTIME%\tools" mkdir "%RUNTIME%\tools"
if not exist "%RUNTIME%\cache" mkdir "%RUNTIME%\cache"

if not exist "%VENV%\Scripts\python.exe" (
    echo [1/3] Creating isolated Python virtual environment...
    python -m venv "%VENV%"
    if errorlevel 1 (
        echo ERROR: Failed to create venv. Make sure Python 3.10+ is installed.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Portable venv already exists.
)

echo [2/3] Upgrading pip inside portable venv...
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Installing subgen + ASR backend (faster-whisper) + pytest...
"%VENV%\Scripts\python.exe" -m pip install -e ".[asr,dev]"
if errorlevel 1 (
    echo ERROR: Package install failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Setup complete!
echo  Run launch_gui.bat to open Subgen Studio.
echo  Optional: Drop portable ffmpeg.exe and ffprobe.exe into:
echo    %RUNTIME%\tools\
echo  To dispose of everything later, simply delete _runtime\
echo ============================================================
pause
