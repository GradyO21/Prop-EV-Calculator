@echo off
rem Starts the PropEV website at http://localhost:8501 (run hidden at logon by the task "PropEV website").
rem Output is appended to logs\site.log. The site picks up each new model from the nightly retrain by itself.
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
echo ===== %DATE% %TIME% ===== >> logs\site.log
"%~dp0venv\Scripts\python.exe" -W ignore -m streamlit run app.py --server.port 8501 --server.headless true --server.address localhost >> logs\site.log 2>&1
