@echo off
setlocal
cd /d "%~dp0"

set "RUNTIME=%~dp0_runtime"
set "HF_HOME=%RUNTIME%\models\huggingface"
set "HUGGINGFACE_HUB_CACHE=%RUNTIME%\models\huggingface\hub"
set "TORCH_HOME=%RUNTIME%\models\torch"
set "XDG_CACHE_HOME=%RUNTIME%\models\xdg"
set "PIP_CACHE_DIR=%RUNTIME%\pip_cache"
set "PATH=%RUNTIME%\tools;%PATH%"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"

if exist "%RUNTIME%\venv\Scripts\python.exe" (
    set "PY=%RUNTIME%\venv\Scripts\python.exe"
) else (
    set "PY=python"
    echo [Note] Portable venv not created yet. Launching GUI with system Python.
    echo        Run setup_portable.bat or open Tab 5 in the GUI to install faster-whisper.
)

echo Launching Subgen Studio GUI...
"%PY%" -m subgen gui --host 127.0.0.1 --port 8765
if errorlevel 1 (
    echo.
    echo Subgen GUI exited with an error. Check output above.
)
pause
