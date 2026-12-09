@echo off
cd /d "%~dp0"
echo Starting Open-Target Stance Detection Studio...
".venv\Scripts\streamlit.exe" run app.py --server.maxUploadSize=4096 --server.maxMessageSize=4096
pause
