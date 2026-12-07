param(
  [Parameter(Mandatory = $true)]
  [string]$InstallDir
)

$ErrorActionPreference = 'Stop'
$DefaultRepo = 'TiLe08/GAIA-Sentinel'
$DefaultBranch = 'main'

function Write-Banner {
  Write-Host '============================================================' -ForegroundColor Cyan
  Write-Host '  Gaia Sentinel - Local Update Utility for Windows' -ForegroundColor Cyan
  Write-Host '============================================================' -ForegroundColor Cyan
  Write-Host "Install folder : $InstallDir"
  Write-Host 'Preserved      : .\data\ (SQLite database), .\.env, .\.gaia-repo'
  Write-Host ''
}

function Normalize-RepoSlug([string]$Raw) {
  if ([string]::IsNullOrWhiteSpace($Raw)) { return '' }
  $slug = $Raw.Trim()
  $slug = $slug -replace '^https?://github\.com/', ''
  $slug = $slug -replace '\.git$', ''
  $slug = $slug.TrimEnd('/')
  return $slug
}

try {
  $InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
  Set-Location -LiteralPath $InstallDir
  Write-Banner

  # Ensure TLS 1.2 is enabled for GitHub HTTPS downloads on Windows PowerShell 5.1
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

  if (Test-Path -LiteralPath (Join-Path $InstallDir '.git')) {
    Write-Host '[Mode: Git Repository Detected]' -ForegroundColor Green
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if (-not $gitCmd) {
      throw '.git directory exists, but git is not installed in PATH.'
    }

    Write-Host 'Fetching latest commits from GitHub...'
    & git pull --ff-only
    if ($LASTEXITCODE -ne 0) {
      throw 'git pull --ff-only failed. If you edited tracked files locally, run: git stash ; git pull ; git stash pop'
    }
  } else {
    Write-Host '[Mode: GitHub ZIP Snapshot Update]' -ForegroundColor Green

    $repoFile = Join-Path $InstallDir '.gaia-repo'
    $repoSlug = $DefaultRepo

    if (Test-Path -LiteralPath $repoFile) {
      $saved = (Get-Content -LiteralPath $repoFile -Raw -ErrorAction SilentlyContinue)
      $normalized = Normalize-RepoSlug $saved
      if ($normalized -match '^[^/\s]+/[^/\s]+$') {
        $repoSlug = $normalized
      }
    }

    $zipUrl = "https://github.com/$repoSlug/archive/refs/heads/$DefaultBranch.zip"
    Write-Host "Repository     : https://github.com/$repoSlug (branch: $DefaultBranch)"
    Write-Host "Downloading    : $zipUrl"

    $tmpDir = Join-Path $env:TEMP ('gaia_sentinel_update_' + [Guid]::NewGuid().ToString('N'))
    $zipPath = Join-Path $tmpDir 'update.zip'
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

    try {
      $headers = @{ 'User-Agent' = 'GaiaSentinel-Updater/1.0' }
      Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -Headers $headers -UseBasicParsing

      Write-Host 'Extracting archive...'
      Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force

      $extracted = Get-ChildItem -LiteralPath $tmpDir -Directory | Select-Object -First 1
      if (-not $extracted) {
        throw 'Downloaded GitHub archive contained no root folder.'
      }

      $preserve = @('data', '.env', '.gaia-repo', 'node_modules', 'update-error.log')
      $items = Get-ChildItem -LiteralPath $extracted.FullName -Force

      Write-Host 'Updating application files (preserving data/ and .env)...'
      foreach ($item in $items) {
        if ($preserve -contains $item.Name) { continue }
        $dest = Join-Path $InstallDir $item.Name
        if ($item.PSIsContainer) {
          if (Test-Path -LiteralPath $dest) {
            Remove-Item -LiteralPath $dest -Recurse -Force
          }
          Copy-Item -LiteralPath $item.FullName -Destination $dest -Recurse -Force
        } else {
          Copy-Item -LiteralPath $item.FullName -Destination $dest -Force
        }
      }

      Write-Host '[OK] Source files updated cleanly.' -ForegroundColor Green
    } finally {
      if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
      }
    }
  }

  Write-Host ''
  Write-Host 'Syncing dependencies with npm install...' -ForegroundColor Cyan
  $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
  if (-not $npmCmd) {
    $npmCmd = Get-Command npm -ErrorAction SilentlyContinue
  }
  if (-not $npmCmd) {
    throw 'npm was not found in PATH. Install Node.js 22.13+ from https://nodejs.org/'
  }

  & $npmCmd.Source install
  if ($LASTEXITCODE -ne 0) {
    throw "npm install exited with code $LASTEXITCODE."
  }

  Write-Host ''
  Write-Host '============================================================' -ForegroundColor Green
  Write-Host '  Update Complete! Your SQLite database and .env are intact.' -ForegroundColor Green
  Write-Host '  Run start-windows.bat to launch Gaia Sentinel.' -ForegroundColor Green
  Write-Host '============================================================' -ForegroundColor Green
  exit 0
} catch {
  $errText = $_.Exception.Message
  $errDetail = ($_ | Out-String)
  $logPath = Join-Path $InstallDir 'update-error.log'
  try {
    @(
      "Gaia Sentinel Update Error ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
      "InstallDir: $InstallDir"
      "Message: $errText"
      ''
      $errDetail
    ) | Set-Content -LiteralPath $logPath -Encoding UTF8
  } catch {
    # Ignore log write errors if directory is read-only
  }

  Write-Host ''
  Write-Host '============================================================' -ForegroundColor Red
  Write-Host '  [ERROR] Gaia Sentinel update failed!' -ForegroundColor Red
  Write-Host '============================================================' -ForegroundColor Red
  Write-Host $errText -ForegroundColor Yellow
  Write-Host ''
  Write-Host "Full error details saved to: $logPath" -ForegroundColor Gray
  exit 1
}
