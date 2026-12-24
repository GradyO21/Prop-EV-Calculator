@echo off
rem Nightly retrain for PropEV, run by the Windows task "PropEV nightly train".
rem Output is appended to logs\train.log.
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
echo ===== %DATE% %TIME% ===== >> logs\train.log
"%~dp0venv\Scripts\python.exe" -W ignore train_model.py >> logs\train.log 2>&1
echo exit code %ERRORLEVEL% >> logs\train.log
