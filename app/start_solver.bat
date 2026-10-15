@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
python "00 CFOP求解判定\绝对公式求解后端\api.py"
