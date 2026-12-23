@echo off
title Comm-Aids Launcher

echo ==========================================
echo      STARTING COMM-AIDS PROJECT
echo ==========================================

:: 1. Activate the Environment
echo Activating Python Environment...
call venv\Scripts\activate

:: 2. Open the Browser automatically
:: We put this BEFORE the python command so it launches the window
echo Opening Browser...
start "" "http://127.0.0.1:5000"

:: 3. Run the Server
echo Starting Server...
python app.py

pause