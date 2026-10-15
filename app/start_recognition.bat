@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
python recognition_backend\web_app.py --host 0.0.0.0 --port 8765
