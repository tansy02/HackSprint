@echo off
rem Double-click to start the demo. It opens in your browser. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -c "import streamlit, daytona_sdk, openai, pathspec" 2>nul
if errorlevel 1 (
  echo Installing packages, this takes a few minutes...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
pause
