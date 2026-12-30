@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUNTIME=%ROOT%\_runtime"

call "%ROOT%\scripts\resolve_python.bat"

if "%PY_KIND%"=="portable" goto :launch
if "%PY_KIND%"=="root_portable" goto :launch
if "%PY_KIND%"=="legacy_venv" goto :launch

if "%LEGACY_VENV_BROKEN%"=="1" goto :prompt_setup
if not defined PY goto :prompt_setup
"%PY%" -c "import yaml" >nul 2>&1
if errorlevel 1 goto :prompt_setup
goto :launch

:prompt_setup
echo Portable Python in _runtime\python is not installed yet or legacy _runtime\venv is broken.
set "RUN_SETUP=Y"
set /p RUN_SETUP="Run setup_portable.bat now to install portable Python inside _runtime\python? [Y/n]: "
if /i "%RUN_SETUP%"=="N" exit /b 1
call "%ROOT%\setup_portable.bat" --no-pause
if errorlevel 1 exit /b 1
call "%ROOT%\scripts\resolve_python.bat"
if not defined PY exit /b 1

:launch
"%PY%" -m subgen tui
