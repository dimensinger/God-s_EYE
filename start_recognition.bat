@echo off
cd /d "d:\魔方打乱识别"
call .venv\Scripts\activate
cd recognition_backend
python web_app.py
