@echo off
REM One-click starter: activates the venv and runs the Flask server.
REM Just double-click this file from now on instead of typing commands manually.

call C:\pdvenv\Scripts\activate.bat
cd /d "%~dp0backend"
python app.py

pause
