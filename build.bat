@echo off
setlocal
cd /d "%~dp0"
python scripts\build_release.py
if errorlevel 1 (
    echo Build failed!
    pause
    exit /b 1
)
echo.
echo Build complete! Artifacts are in %~dp0dist\
pause
