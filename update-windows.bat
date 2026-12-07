@echo off
setlocal enabledelayedexpansion
title Gaia Sentinel — GitHub Auto-Updater
echo ============================================================
echo   Gaia Sentinel — Local Update Utility (Windows)
echo ============================================================
echo.
echo Preserves: .\data\ (SQLite checkpoints ^& discoveries) and .\.env
echo.

if exist ".git" (
  echo [Mode: Git Repository Detected]
  where git >nul 2>nul
  if %errorlevel% neq 0 (
    echo [ERROR] .git folder exists but git is not installed in PATH.
    pause
    exit /b 1
  )
  echo Fetching latest commits from origin...
  git pull --ff-only
  if %errorlevel% neq 0 (
    echo [WARN] Fast-forward pull could not complete cleanly.
    echo If you modified tracked files, run: git stash ^&^& git pull ^&^& git stash pop
    pause
    exit /b 1
  )
  echo.
  echo Refreshing npm packages...
  call npm install
  echo.
  echo [DONE] Gaia Sentinel updated cleanly. Run start-windows.bat to launch.
  pause
  exit /b 0
)

echo [Mode: GitHub ZIP Install Detected (no .git directory)]
set "REPO_FILE=.gaia-repo"
set "REPO_SLUG="
set "BRANCH=main"

if exist "%REPO_FILE%" (
  set /p REPO_SLUG=<"%REPO_FILE%"
)

if "%REPO_SLUG%"=="" (
  echo Enter your GitHub repository as owner/repo (example: TimLehmann/GAIA-Sentinel)
  echo or paste the full https://github.com/owner/repo URL:
  set /p REPO_INPUT="GitHub Repo: "
  set "REPO_SLUG=!REPO_INPUT:https://github.com/=!"
  set "REPO_SLUG=!REPO_SLUG:http://github.com/=!"
  set "REPO_SLUG=!REPO_SLUG:.git=!"
  if "!REPO_SLUG:~-1!"=="/" set "REPO_SLUG=!REPO_SLUG:~0,-1!"
  if "!REPO_SLUG!"=="" (
    echo [ERROR] No repository specified. Update cancelled.
    pause
    exit /b 1
  )
  echo !REPO_SLUG!>"%REPO_FILE%"
  echo Saved repository "!REPO_SLUG!" to %REPO_FILE% for one-click future updates.
) else (
  echo Using saved GitHub repo: %REPO_SLUG% (edit or delete %REPO_FILE% to change)
)

echo.
echo Downloading latest snapshot from https://github.com/%REPO_SLUG%/archive/refs/heads/%BRANCH%.zip ...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$repo = '%REPO_SLUG%'; $branch = '%BRANCH%';" ^
  "$zipUrl = 'https://github.com/' + $repo + '/archive/refs/heads/' + $branch + '.zip';" ^
  "$tmpDir = Join-Path $env:TEMP ('gaia_sentinel_update_' + [Guid]::NewGuid().ToString('N'));" ^
  "$zipPath = Join-Path $tmpDir 'update.zip';" ^
  "New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null;" ^
  "try {" ^
  "  Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing;" ^
  "  Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force;" ^
  "  $extracted = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1;" ^
  "  if (-not $extracted) { throw 'Downloaded archive had no root folder.' }" ^
  "  $preserve = @('data', '.env', '.gaia-repo', 'node_modules');" ^
  "  Get-ChildItem -Path $extracted.FullName -Force | ForEach-Object {" ^
  "    if ($preserve -contains $_.Name) { return }" ^
  "    $dest = Join-Path (Get-Location).Path $_.Name;" ^
  "    if ($_.PSIsContainer) {" ^
  "      if (Test-Path $dest) { Remove-Item -Path $dest -Recurse -Force }" ^
  "      Copy-Item -Path $_.FullName -Destination $dest -Recurse -Force;" ^
  "    } else {" ^
  "      Copy-Item -Path $_.FullName -Destination $dest -Force;" ^
  "    }" ^
  "  };" ^
  "  Write-Host '[OK] Source files updated. Preserved data/, .env, and .gaia-repo.' -ForegroundColor Green;" ^
  "} finally {" ^
  "  if (Test-Path $tmpDir) { Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue }" ^
  "}"

if %errorlevel% neq 0 (
  echo.
  echo [ERROR] Download or extraction failed. Verify repo slug in %REPO_FILE% and branch name (%BRANCH%).
  pause
  exit /b 1
)

echo.
echo Syncing dependencies with npm install...
call npm install
if %errorlevel% neq 0 (
  echo [WARN] npm install reported an error. Try running: npm install
  pause
  exit /b 1
)

echo.
echo ============================================================
echo   Update Complete! Your SQLite database and .env are intact.
echo   Double-click start-windows.bat to launch Gaia Sentinel.
echo ============================================================
pause
