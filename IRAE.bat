@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] The IRAE runtime environment is not installed.
    echo Run install.bat first.
    pause
    exit /b 1
)

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
".venv\Scripts\python.exe" -m annotator %*
if errorlevel 1 (
    echo.
    echo [ERROR] IRAE terminated with an error. See logs\annotator.log.
    pause
)
