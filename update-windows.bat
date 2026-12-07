@echo off
setlocal enabledelayedexpansion
title Gaia Sentinel - GitHub Auto-Updater
cd /d "%~dp0"

if not exist "%~dp0scripts\update-windows.ps1" (
  echo [ERROR] Missing scripts\update-windows.ps1 in "%~dp0"
  echo Download the latest release from https://github.com/TiLe08/GAIA-Sentinel
  pause
  exit /b 1
)

set "RUNNER_PS1=%TEMP%\gaia-sentinel-updater-%RANDOM%.ps1"
copy /y "%~dp0scripts\update-windows.ps1" "%RUNNER_PS1%" >nul

rem Run PowerShell and pause inside one parenthesized block so cmd.exe holds it in memory
rem even when the update replaces update-windows.bat on disk.
(
  powershell -NoProfile -ExecutionPolicy Bypass -File "%RUNNER_PS1%" -InstallDir "%~dp0."
  set "UPD_EXIT=!ERRORLEVEL!"
  del /f /q "%RUNNER_PS1%" >nul 2>nul
  echo.
  pause
  exit /b !UPD_EXIT!
)
