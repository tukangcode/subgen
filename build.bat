@echo off
setlocal
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUNTIME=%ROOT%\_runtime"

call "%ROOT%\scripts\resolve_python.bat"
if not defined PY (
    echo ERROR: No working Python found. Run setup_portable.bat first.
    pause
    exit /b 1
)

"%PY%" "%ROOT%\scripts\build_release.py"
if errorlevel 1 (
    echo Build failed!
    pause
    exit /b 1
)
echo.
echo Build complete! Artifacts are in %ROOT%\dist\
pause
