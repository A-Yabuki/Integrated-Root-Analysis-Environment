@echo off
setlocal
cd /d "%~dp0"

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv was not found.
    echo Install Python 3.14 and uv, then run this file again.
    echo Example: python -m pip install uv
    pause
    exit /b 1
)

echo Installing the locked IRAE runtime environment...
uv sync --frozen --no-dev
if errorlevel 1 (
    echo [ERROR] IRAE installation failed.
    pause
    exit /b 1
)

echo.
echo Installation completed. Start IRAE with IRAE.bat.
pause
