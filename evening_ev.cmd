@echo off
rem Evening EV run on data\lines\lines_today.csv, run by the Windows task "PropEV evening EV".
rem Output is appended to logs\ev.log; results go to data\ev\ev_<date>.csv.
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
echo ===== %DATE% %TIME% ===== >> logs\ev.log
"%~dp0venv\Scripts\python.exe" -W ignore evening_ev.py >> logs\ev.log 2>&1
echo exit code %ERRORLEVEL% >> logs\ev.log
