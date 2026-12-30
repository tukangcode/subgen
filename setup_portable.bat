@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUNTIME=%ROOT%\_runtime"
set "PY_DIR=%RUNTIME%\python"
set "PY=%PY_DIR%\python.exe"
set "VENV=%RUNTIME%\venv"

set "NO_PAUSE=0"
set "FORCE_PY=0"
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"
if /i "%~1"=="--reinstall-python" set "FORCE_PY=1"
shift
goto :parse_args
:args_done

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

echo ============================================================
echo  Subgen Portable Setup - Self-Contained Single-Folder Python
echo ============================================================
echo  Portable Python, packages, models, and caches install inside:
echo    %RUNTIME%
echo  No system Python required. Survives USB/SSD drive-letter changes.
echo  Nothing is saved to C:\Users\...\AppData or Windows Registry.
echo ============================================================
echo.

if not exist "%RUNTIME%" mkdir "%RUNTIME%"
if not exist "%RUNTIME%\models\huggingface\hub" mkdir "%RUNTIME%\models\huggingface\hub"
if not exist "%RUNTIME%\models\torch" mkdir "%RUNTIME%\models\torch"
if not exist "%RUNTIME%\tools" mkdir "%RUNTIME%\tools"
if not exist "%RUNTIME%\cache" mkdir "%RUNTIME%\cache"
if not exist "%RUNTIME%\pip_cache" mkdir "%RUNTIME%\pip_cache"

echo [1/4] Setting up self-contained portable Python inside _runtime\python ...
set "PS_FORCE="
if "%FORCE_PY%"=="1" set "PS_FORCE=-Force"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\scripts\bootstrap_python.ps1" -RuntimeDir "%RUNTIME%" -ProjectRoot "%ROOT%" %PS_FORCE%
if errorlevel 1 goto :err_python

if not exist "%PY%" goto :err_python
"%PY%" -c "import sys; print('  Using:', sys.executable, 'Python', sys.version.split()[0])"
if errorlevel 1 goto :err_python

set "PATH=%RUNTIME%\tools;%PY_DIR%;%PY_DIR%\Scripts;%PATH%"
if exist "%PY_DIR%\tcl\tcl8.6\init.tcl" set "TCL_LIBRARY=%PY_DIR%\tcl\tcl8.6"
if exist "%PY_DIR%\tcl\tk8.6\tk.tcl" set "TK_LIBRARY=%PY_DIR%\tcl\tk8.6"

echo.
echo [2/4] Checking pip inside portable Python...
"%PY%" -m pip install --upgrade pip --no-warn-script-location
if not errorlevel 1 goto :step_install
echo [Warn] Could not upgrade pip online; continuing with bundled pip.
"%PY%" -m pip --version
if errorlevel 1 goto :err_install

:step_install
echo.
echo [3/4] Installing subgen + ASR backend faster-whisper + pytest...
"%PY%" -m pip install --no-warn-script-location -e ".[asr,dev]"
if errorlevel 1 goto :err_install

echo.
echo [4/4] Finalizing drive-letter-portable paths and checking legacy venv...
"%PY%" "%ROOT%\src\subgen\utils\paths.py" --sync-portable-pth
if errorlevel 1 goto :err_install

set "PYTHONPATH="
"%PY%" -c "import subgen, yaml, faster_whisper; print('  Verified portable import:', subgen.__file__)"
if errorlevel 1 goto :err_verify

if not exist "%VENV%" goto :setup_done
"%VENV%\Scripts\python.exe" -c "import sys" >nul 2>&1
if not errorlevel 1 goto :legacy_venv_working
echo [Cleanup] Removing broken legacy non-portable _runtime\venv ...
rmdir /s /q "%VENV%"
echo [Cleanup] Removed old _runtime\venv cleanly. Your models, cache, and secrets were kept.
goto :setup_done

:legacy_venv_working
echo [Note] Legacy _runtime\venv still exists alongside _runtime\python.
echo        Subgen now uses _runtime\python automatically; you may delete _runtime\venv anytime.

:setup_done
echo.
echo ============================================================
echo  Portable setup complete!
echo  Python interpreter: %PY%
echo  Run launch_gui.bat to open Subgen Studio.
echo  Optional: Drop portable ffmpeg.exe and ffprobe.exe into:
echo    %RUNTIME%\tools\
echo  You can move this folder to any drive or PC without reinstalling Python.
echo  To dispose of everything later, simply delete _runtime\
echo ============================================================
if "%NO_PAUSE%"=="0" pause
exit /b 0

:err_python
echo.
echo ERROR: Failed to set up portable Python in %PY_DIR%.
echo Make sure you have an internet connection on first setup and try again.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:err_install
echo.
echo ERROR: Package install failed inside portable Python.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:err_verify
echo.
echo ERROR: Portable import verification failed.
if "%NO_PAUSE%"=="0" pause
exit /b 1
