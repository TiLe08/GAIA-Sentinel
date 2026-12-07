@echo off
title Gaia Sentinel — Local Observatory Server
echo ============================================================
echo   Gaia Sentinel — Starting Local Windows Observatory Server
echo ============================================================
where node >nul 2>nul
if %errorlevel% neq 0 (
  echo Error: Node.js 22+ is required. Download from https://nodejs.org/
  pause
  exit /b 1
)
if not exist "node_modules" (
  echo Installing dependencies...
  call npm install
)
echo Starting Gaia Sentinel on http://localhost:3000 ...
echo SQLite checkpoint database will be stored in .\data\gaia-sentinel.db
start "" http://localhost:3000
call npm run dev
pause
