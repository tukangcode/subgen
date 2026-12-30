@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUNTIME=%ROOT%\_runtime"

call "%ROOT%\scripts\resolve_python.bat"

if "%PY_KIND%"=="portable" goto :launch
if "%PY_KIND%"=="root_portable" goto :launch
if "%PY_KIND%"=="legacy_venv" goto :launch_legacy

if "%LEGACY_VENV_BROKEN%"=="1" goto :offer_setup_broken
if not defined PY goto :offer_setup_missing

"%PY%" -c "import yaml" >nul 2>&1
if errorlevel 1 goto :offer_setup_deps

echo [Note] Portable _runtime\python not installed yet. Launching GUI with system Python.
echo        Run setup_portable.bat anytime to bundle a 100%% portable Python inside this folder.
goto :launch

:offer_setup_broken
echo ============================================================
echo  Old _runtime\venv is not portable and points to a missing Python.
echo  Subgen now bundles a self-contained Python inside _runtime\python\
echo  so this folder works on any drive letter or Windows PC.
echo ============================================================
goto :prompt_setup

:offer_setup_missing
echo ============================================================
echo  No working Python found in _runtime\python or system PATH.
echo  Subgen can download a self-contained portable Python directly
echo  inside this folder at _runtime\python\ now.
echo ============================================================
goto :prompt_setup

:offer_setup_deps
echo ============================================================
echo  Portable _runtime\python is not installed yet and system Python
echo  is missing required packages.
echo ============================================================

:prompt_setup
set "RUN_SETUP=Y"
set /p RUN_SETUP="Run setup_portable.bat now to install portable Python inside _runtime\python? [Y/n]: "
if /i "%RUN_SETUP%"=="N" goto :no_python_exit
call "%ROOT%\setup_portable.bat" --no-pause
if errorlevel 1 goto :setup_failed
call "%ROOT%\scripts\resolve_python.bat"
if not defined PY goto :setup_failed
goto :launch

:launch_legacy
echo [Note] Using legacy _runtime\venv. Run setup_portable.bat anytime to upgrade to portable _runtime\python.

:launch
echo Launching Subgen Studio GUI...
"%PY%" -m subgen gui --host 127.0.0.1 --port 8765
if errorlevel 1 (
    echo.
    echo Subgen GUI exited with an error. Check output above.
)
pause
exit /b 0

:no_python_exit
echo Cancelled. Run setup_portable.bat whenever you are ready to install portable Python.
pause
exit /b 1

:setup_failed
echo.
echo Portable setup did not complete. Fix the error above and run setup_portable.bat again.
pause
exit /b 1
