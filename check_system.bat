@echo off
REM MATCH ANALYSIS AI - pre-run system check (Windows). Double-click or run from the VS Code terminal.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=".venv\Scripts\python.exe") else (set PY=python)
%PY% app.py --check
pause
