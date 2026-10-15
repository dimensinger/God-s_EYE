@echo off
title Stop GodsEYE Backends
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_backends.ps1"
echo.
pause
