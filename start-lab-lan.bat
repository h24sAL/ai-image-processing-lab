@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-lab-lan.ps1"
exit /b %ERRORLEVEL%
