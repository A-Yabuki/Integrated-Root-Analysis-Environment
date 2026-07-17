@echo off
setlocal
cd /d "%~dp0"
"./.venv/Scripts/activate"
set PYTHONPATH=src
python -m annotator %*
