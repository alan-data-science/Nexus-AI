@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\start_local_app.ps1"
if errorlevel 1 (
    echo.
    echo NEXUS AI could not be started. Review the error above.
    pause
)
