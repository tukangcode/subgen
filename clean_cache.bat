@echo off
setlocal
cd /d "%~dp0"

set "RUNTIME=%~dp0_runtime"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
if exist "%RUNTIME%\venv\Scripts\python.exe" (
    set "PY=%RUNTIME%\venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo ============================================================
echo  Subgen Storage & Runtime Cleaner
echo ============================================================
echo  1. Clean heavy audio WAV/stem files (KEEP transcripts)
echo  2. Clean ALL stage cache (_runtime\cache)
echo  3. Delete downloaded AI models + pip cache (_runtime\models)
echo  4. DISPOSE ENTIRE _runtime\ folder (venv + models + cache + tools)
echo  5. Cancel
echo ============================================================
set /p CHOICE="Choose [1-5]: "

if "%CHOICE%"=="1" (
    "%PY%" -m subgen clean --audio-only
) else if "%CHOICE%"=="2" (
    "%PY%" -m subgen clean --all
) else if "%CHOICE%"=="3" (
    "%PY%" -m subgen clean --models
) else if "%CHOICE%"=="4" (
    set /p CONFIRM="Type YES to permanently delete %RUNTIME%: "
    if /i "%CONFIRM%"=="YES" (
        rmdir /s /q "%RUNTIME%"
        echo Disposed %RUNTIME% cleanly.
    ) else (
        echo Cancelled.
    )
) else (
    echo Cancelled.
)
pause
