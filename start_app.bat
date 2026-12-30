@echo off
REM MATCH ANALYSIS AI - start the dashboard (Windows). Runs on 127.0.0.1 only.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=".venv\Scripts\python.exe") else (set PY=python)
%PY% app.py
pause
