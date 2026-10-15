@echo off
chcp 65001 >nul
title GodsEYE Local App
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_backends.ps1" -IncludeVideoRecognition
if errorlevel 1 exit /b 1
cd /d "%~dp0前端ui"
call npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
