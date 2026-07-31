@echo off
setlocal
set "PYTHONPATH=%~dp0src"
uv run python -m irae_cli %*
exit /b %ERRORLEVEL%
