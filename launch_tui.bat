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
)

"%PY%" -m subgen tui
