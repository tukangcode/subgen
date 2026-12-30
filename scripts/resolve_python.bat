@echo off
REM Shared portable Python resolver (runs in caller's setlocal scope).
REM Sets: ROOT, RUNTIME, PY, PY_KIND, LEGACY_VENV_BROKEN, and portable env vars.

if defined ROOT goto :have_root
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
:have_root
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if not defined RUNTIME set "RUNTIME=%ROOT%\_runtime"

set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "HF_HOME=%RUNTIME%\models\huggingface"
set "HUGGINGFACE_HUB_CACHE=%RUNTIME%\models\huggingface\hub"
set "TORCH_HOME=%RUNTIME%\models\torch"
set "XDG_CACHE_HOME=%RUNTIME%\models\xdg"
set "AUDIO_SEPARATOR_MODEL_DIR=%RUNTIME%\models\audio_separator"
set "PIP_CACHE_DIR=%RUNTIME%\pip_cache"
set "PYTHONPATH=%ROOT%\src"

set "PY="
set "PY_KIND="
set "LEGACY_VENV_BROKEN=0"
set "_PY_EXTRA_PATH="

REM 1. Preferred: self-contained portable Python inside _runtime\python\
if not exist "%RUNTIME%\python\python.exe" goto :try_root_python
"%RUNTIME%\python\python.exe" -c "import sys" >nul 2>&1
if errorlevel 1 goto :try_root_python
set "PY=%RUNTIME%\python\python.exe"
set "PY_KIND=portable"
set "_PY_EXTRA_PATH=%RUNTIME%\python;%RUNTIME%\python\Scripts;"
if exist "%RUNTIME%\python\tcl\tcl8.6\init.tcl" set "TCL_LIBRARY=%RUNTIME%\python\tcl\tcl8.6"
if exist "%RUNTIME%\python\tcl\tk8.6\tk.tcl" set "TK_LIBRARY=%RUNTIME%\python\tcl\tk8.6"
goto :finalize_path

:try_root_python
REM 2. Optional: portable Python placed directly inside <subgen>\python\
if not exist "%ROOT%\python\python.exe" goto :try_legacy_venv
"%ROOT%\python\python.exe" -c "import sys" >nul 2>&1
if errorlevel 1 goto :try_legacy_venv
set "PY=%ROOT%\python\python.exe"
set "PY_KIND=root_portable"
set "_PY_EXTRA_PATH=%ROOT%\python;%ROOT%\python\Scripts;"
if exist "%ROOT%\python\tcl\tcl8.6\init.tcl" set "TCL_LIBRARY=%ROOT%\python\tcl\tcl8.6"
if exist "%ROOT%\python\tcl\tk8.6\tk.tcl" set "TK_LIBRARY=%ROOT%\python\tcl\tk8.6"
goto :finalize_path

:try_legacy_venv
REM 3. Legacy _runtime\venv (only if it still points to a valid Python on this machine)
if not exist "%RUNTIME%\venv\Scripts\python.exe" goto :try_system_python
"%RUNTIME%\venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if errorlevel 1 goto :mark_broken_venv
set "PY=%RUNTIME%\venv\Scripts\python.exe"
set "PY_KIND=legacy_venv"
set "_PY_EXTRA_PATH=%RUNTIME%\venv\Scripts;"
goto :finalize_path

:mark_broken_venv
set "LEGACY_VENV_BROKEN=1"

:try_system_python
REM 4. Fallback: system Python on PATH (verified to exclude missing Python / Windows Store stub)
python -c "import sys" >nul 2>&1
if errorlevel 1 goto :finalize_path
set "PY=python"
set "PY_KIND=system"

:finalize_path
set "PATH=%RUNTIME%\tools;%_PY_EXTRA_PATH%%PATH%"
set "_PY_EXTRA_PATH="
goto :eof
