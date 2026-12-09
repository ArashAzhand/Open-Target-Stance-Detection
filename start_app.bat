@echo off
cd /d "%~dp0"
echo Starting Open-Target Stance Detection Studio...
".venv\Scripts\streamlit.exe" run app.py
pause
