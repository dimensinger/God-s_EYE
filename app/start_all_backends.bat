@echo off
title GodsEYE Backends
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_backends.ps1" -IncludeVideoRecognition
echo.
pause
