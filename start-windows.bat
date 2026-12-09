@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title Gaia Sentinel - Local Observatory Server
echo ============================================================
echo   Gaia Sentinel - Local Windows Observatory Workstation
echo ============================================================
echo.

where node >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Node.js 22.13+ is required. Download from https://nodejs.org/
  pause
  exit /b 1
)

for /f "tokens=1" %%v in ('node -v') do set "NODE_VER=%%v"
echo Detected Node.js %NODE_VER%

node -e "const [maj,min]=process.versions.node.split('.').map(Number); if (maj < 22 || (maj === 22 && min < 13)) process.exit(1);"
if errorlevel 1 (
  echo [ERROR] Gaia Sentinel requires Node.js 22.13 or newer for built-in SQLite support.
  echo Please update Node.js from https://nodejs.org/
  pause
  exit /b 1
)

if not exist "node_modules" (
  echo Installing dependencies - pure JS/TS, no C++ compiler required...
  call npm install
  if errorlevel 1 (
    echo [ERROR] npm install failed. Check your internet connection and retry.
    pause
    exit /b 1
  )
)

echo.
echo Starting Gaia Sentinel on http://localhost:3000 ...
echo SQLite checkpoint database: %CD%\data\gaia-sentinel.db
echo Tip: Run update-windows.bat anytime to pull updates from GitHub without losing data.
echo Waiting for server to come online before opening your browser...
start /b "" node -e "const http=require('http');const cp=require('child_process');const deadline=Date.now()+90000;(function poll(){if(Date.now()>deadline)process.exit(0);const req=http.get('http://127.0.0.1:3000/api/health',res=>{res.resume();if(res.statusCode===200){cp.exec('start \"\" http://localhost:3000');process.exit(0);}else{setTimeout(poll,350);}});req.on('error',()=>setTimeout(poll,350));req.setTimeout(1500,()=>{req.destroy();setTimeout(poll,350);});})();"
call npx tsx server.ts
if errorlevel 1 (
  echo.
  echo [INFO] tsx exited with code !errorlevel!. Attempting native Node TypeScript runner fallback...
  node --no-warnings server.ts
  if errorlevel 1 (
    echo.
    echo [ERROR] Server failed to start. Try running: npm install
    pause
    exit /b 1
  )
)
pause
