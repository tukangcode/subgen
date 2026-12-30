@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUNTIME=%ROOT%\_runtime"

call "%ROOT%\scripts\resolve_python.bat"

echo ============================================================
echo  Subgen Storage and Runtime Cleaner
echo ============================================================
echo  1. Clean heavy audio WAV/stem files - KEEP transcripts
echo  2. Clean ALL stage cache - _runtime\cache
echo  3. Delete downloaded AI models and pip cache - _runtime\models
echo  4. DISPOSE ENTIRE _runtime\ folder - python, venv, models, cache, tools
echo  5. Cancel
echo ============================================================
set "CHOICE="
set /p CHOICE="Choose [1-5]: "

if "%CHOICE%"=="1" goto :clean_audio
if "%CHOICE%"=="2" goto :clean_all
if "%CHOICE%"=="3" goto :clean_models
if "%CHOICE%"=="4" goto :dispose_runtime
echo Cancelled.
pause
exit /b 0

:clean_audio
if not defined PY goto :missing_py
"%PY%" -m subgen clean --audio-only
pause
exit /b 0

:clean_all
if not defined PY goto :missing_py
"%PY%" -m subgen clean --all
pause
exit /b 0

:clean_models
if not defined PY goto :missing_py
"%PY%" -m subgen clean --models
pause
exit /b 0

:dispose_runtime
set "CONFIRM="
set /p CONFIRM="Type YES to permanently delete %RUNTIME%: "
if /i "%CONFIRM%"=="YES" goto :do_dispose
echo Cancelled.
pause
exit /b 0

:do_dispose
if exist "%RUNTIME%" rmdir /s /q "%RUNTIME%"
echo Disposed %RUNTIME% cleanly.
pause
exit /b 0

:missing_py
echo ERROR: No working Python found. Run setup_portable.bat first, or choose Option 4 to dispose _runtime\.
pause
exit /b 1
